"""Tests for shared/judge.py.

On a developer machine these run without isolation (the judge is not root).
The tests at the bottom check the isolation itself and only run as root inside
a container; scripts/test_judge_in_docker.sh does that.
"""

import importlib.util
import math
import os
import sys
from pathlib import Path

import pytest

ROOT = os.geteuid() == 0 and os.path.exists("/.dockerenv")
if os.geteuid() != 0:
    os.environ["JUDGE_ALLOW_UNSANDBOXED"] = "1"

JUDGE = Path(__file__).resolve().parent.parent / "shared" / "judge.py"
spec = importlib.util.spec_from_file_location("judge", str(JUDGE))
judge = importlib.util.module_from_spec(spec)
sys.modules["judge"] = judge
spec.loader.exec_module(judge)

SOLUTION = r'''
import math, os, sys, time

CONSTANT = {"a": (1, 2)}

class Custom(Exception):
    pass

def echo(value):
    return value

def add(a, b=0):
    return a + b

def named(name="x", target="y", source="z"):
    return name + target + source

def boom(kind):
    if kind == "value":
        raise ValueError("bad value")
    if kind == "key":
        raise KeyError("missing")
    if kind == "unicode":
        return b"\xff".decode("utf-8")
    if kind == "custom":
        raise Custom("mine")
    if kind == "exit":
        raise SystemExit(0)
    raise RuntimeError("other")

class Counter:
    limit = 99
    def __init__(self, start=0):
        self.value = start
    def bump(self, by=1):
        self.value += by
        return self.value
    def __len__(self):
        return self.value
    def __getitem__(self, index):
        return index * 2
    def __call__(self, x):
        return x + self.value
    def _hidden(self):
        return "hidden"
    @classmethod
    def starting_at(cls, start):
        return cls(start)

def make(start=0):
    return Counter(start)

def use(counter):
    return counter.bump(10)

def gen(n):
    for i in range(n):
        yield i

def noisy():
    print("printing to stdout")
    sys.stdout.flush()
    os.write(1, b"raw write\n")
    return "ok"

def hang():
    time.sleep(60)

def nap(seconds):
    time.sleep(seconds)
    return seconds

def die(code=0):
    os._exit(code)

def whoami():
    return os.geteuid()

def root(x):
    return math.sqrt(x)

def huge(n):
    return "x" * n

def forge(frame_hex):
    # Write raw bytes into the reply channel, then never answer properly.
    os.write(int(sys.argv[3]), bytes.fromhex(frame_hex))
    time.sleep(60)

def write_file(name, text):
    with open(name, "w") as handle:
        handle.write(text)
    return os.path.abspath(name)

def read_file(path):
    with open(path) as handle:
        return handle.read()
'''


@pytest.fixture()
def box(tmp_path):
    path = tmp_path / "sol.py"
    path.write_text(SOLUTION)
    sandbox = judge.Sandbox(str(path), timeout=20)
    yield sandbox
    sandbox.close()


def frame(message_bytes):
    import struct
    return (struct.pack(">Q", len(message_bytes)) + message_bytes).hex()


# ------------------------------------------------------------ values


@pytest.mark.parametrize("value", [
    None, True, False, 0, -7, 2 ** 80, 1.5, -0.0, "", "héllo \u2603", b"", b"\x00\xff", [], [1, [2, (3, 4)]],
    (), (1,), {"a": 1, "b": [1, 2]}, {1: "a", (1, 2): [3]}, {"__x__": 1}, {"__tuple__": 5}, {1, 2, 3}, set(),
    float("inf"), float("-inf"), [(97, 98), (256, 256)],
])
def test_values_cross_unchanged(box, value):
    result = box.module.echo(value)
    assert result == value and type(result) is type(value)


def test_nan_and_nested_types(box):
    assert math.isnan(box.module.echo(float("nan")))
    result = box.module.echo({"k": (1, [2.5, None], {"z": b"q"})})
    assert result == {"k": (1, [2.5, None], {"z": b"q"})}
    assert type(result["k"]) is tuple and type(result["k"][1]) is list


def test_numpy_arrays_keep_dtype_and_shape(box):
    numpy = pytest.importorskip("numpy")
    cases = [
        numpy.arange(12, dtype="int64").reshape(3, 4), numpy.array([[1.5, float("nan")]], dtype="float32"),
        numpy.array(7, dtype="uint16"), numpy.zeros((0, 3), dtype="float64"), numpy.array([True, False]),
        numpy.arange(20, dtype="int32").reshape(4, 5)[::2, ::-1], numpy.array([1 + 2j], dtype="complex64"),
        numpy.array([70000], dtype="uint64"),
    ]
    for array in cases:
        result = box.module.echo(array)
        assert isinstance(result, numpy.ndarray) and result.dtype == array.dtype and result.shape == array.shape
        assert numpy.array_equal(result, array, equal_nan=array.dtype.kind == "f")
    assert box.module.echo(numpy.float32(1.5)) == 1.5 and type(box.module.echo(numpy.int64(3))) is int
    with pytest.raises(TypeError):
        box.module.echo(numpy.array(["a"], dtype=object))


def test_torch_tensors_keep_dtype_and_shape(box):
    torch = pytest.importorskip("torch")
    for tensor in (torch.randn(2, 3, 4), torch.arange(5), torch.tensor(2.5, dtype=torch.float64),
                   torch.zeros(0, 2), torch.tensor([True, False]), torch.randn(3, requires_grad=True)):
        result = box.module.echo(tensor)
        assert isinstance(result, torch.Tensor) and result.dtype == tensor.dtype and result.shape == tensor.shape
        assert torch.equal(result, tensor.detach())
    assert box.run("import torch\nresult = (x * 2).sum()", x=torch.ones(3)).item() == 6.0


def test_dtypes_cross_as_values(box):
    torch = pytest.importorskip("torch")
    numpy = pytest.importorskip("numpy")
    for dtype in (torch.float64, torch.float32, torch.bfloat16, torch.int64, torch.bool):
        assert box.module.echo(dtype) is dtype
    assert box.module.echo(numpy.dtype("float32")) == numpy.dtype("float32")
    model = box.run("import torch\nresult = torch.nn.Linear(2, 2)")
    model.to(torch.float64)                                  # a handle method called with a dtype
    assert box.get("weight.dtype", on=model) is torch.float64


def test_named_tuples_keep_their_field_names(box):
    import collections
    torch = pytest.importorskip("torch")
    Point = collections.namedtuple("Point", "x y")
    result = box.module.echo(Point(1, [2]))
    assert result == (1, [2]) and result.x == 1 and result.y == [2] and isinstance(result, tuple)
    keys = box.run("import torch\nm = torch.nn.Linear(2, 2)\nresult = m.load_state_dict(m.state_dict())")
    assert keys.missing_keys == [] and keys.unexpected_keys == []
    best = box.run("import torch\nresult = torch.max(torch.tensor([[1., 2.], [3., 0.]]), dim=0)")
    assert best.values.tolist() == [3.0, 2.0] and best.indices.tolist() == [1, 0]
    stat = box.run("import os\nresult = os.stat('/')")      # names do not cover every field
    assert type(stat) is tuple and len(stat) == 10
    with pytest.raises(AttributeError):
        result.z


def test_things_that_cannot_cross(box):
    with pytest.raises(TypeError, match="cannot cross"):
        box.module.echo(object())
    with pytest.raises(TypeError):
        box.module.echo(lambda: 1)


# ------------------------------------------------------------- calls


def test_calls_arguments_and_constants(box):
    assert box.module.add(2, 3) == 5 and box.module.add(2, b=5) == 7 and box.call("add", 1) == 1
    assert box.module.named(name="a", target="b", source="c") == "abc"
    assert box.call("named", name="a") == "ayz"
    assert box.get("CONSTANT") == {"a": (1, 2)}


def test_exceptions_cross_by_type(box):
    with pytest.raises(ValueError, match="bad value") as caught:
        box.module.boom("value")
    assert isinstance(caught.value, judge.RemoteError) and caught.value.remote_type == "ValueError"
    assert "boom" in caught.value.remote_traceback
    with pytest.raises(KeyError):
        box.module.boom("key")
    with pytest.raises(ValueError) as caught:  # UnicodeDecodeError is a ValueError
        box.module.boom("unicode")
    assert caught.value.remote_type == "UnicodeDecodeError"
    with pytest.raises(RuntimeError):
        box.module.boom("other")
    with pytest.raises(judge.RemoteError) as caught:
        box.module.boom("custom")
    assert caught.value.remote_type == "Custom" and not isinstance(caught.value, ValueError)
    with pytest.raises(AttributeError):
        box.module.no_such_function()
    with pytest.raises(TypeError):
        box.module.add()


def test_every_listed_exception_type_can_be_raised():
    for name in judge.EXCEPTIONS:
        error = judge._remote_exception({"type": name, "mro": [name, "Exception"], "message": "m"})
        assert isinstance(error, judge.RemoteError) and isinstance(error, getattr(__builtins__, name, None) or
                                                                   __import__("builtins").__dict__[name])
    plain = judge._remote_exception("garbage")
    assert type(plain) is judge.RemoteError


def test_system_exit_in_solution_code_is_an_error_not_an_exit(box):
    with pytest.raises(judge.RemoteError) as caught:
        box.module.boom("exit")
    assert caught.value.remote_type == "SystemExit"
    assert box.module.add(1, 1) == 2


def test_objects_stay_remote(box):
    counter = box.module.make(5)
    assert isinstance(counter, judge.RemoteObject) and "Counter" in repr(counter)
    assert counter.bump(2) == 7 and len(counter) == 7 and counter[3] == 6 and counter(1) == 8
    assert box.get("value", on=counter) == 7
    assert box.module.use(counter) == 17 and counter.bump(0) == 17
    assert box.call_on(counter, "_hidden") == "hidden"
    assert bool(counter) is True
    assert box.module.Counter(3).bump() == 4
    assert box.module.Counter.starting_at(40).bump() == 41
    assert box.get("Counter.limit") == 99
    with pytest.raises(AttributeError):
        counter._private


def test_generators_are_drained_with_a_limit(box):
    assert list(box.module.gen(5)) == [0, 1, 2, 3, 4]
    assert box.take(box.module.gen(10 ** 12), limit=3) == [0, 1, 2]


def test_objects_of_another_sandbox_are_rejected(box, tmp_path):
    other_path = tmp_path / "other.py"
    other_path.write_text(SOLUTION)
    with judge.Sandbox(str(other_path)) as other:
        with pytest.raises(judge.SandboxError, match="different sandbox"):
            box.module.use(other.module.make(1))


def test_scenarios_run_next_to_the_solution(box):
    assert box.run("result = sol.add(x, 2) * 2", x=3) == 10
    assert box.run("y = 1") is None
    with pytest.raises(ZeroDivisionError):
        box.run("result = 1 / 0")
    with pytest.raises(judge.RemoteError) as caught:
        box.run("def broken(:")
    assert caught.value.remote_type == "SyntaxError"


def test_before_import_and_environment(tmp_path):
    path = tmp_path / "sol.py"
    path.write_text(SOLUTION)
    ban = "import math\ndef banned(*args):\n    raise RuntimeError('math.sqrt is not allowed here')\nmath.sqrt = banned\n"
    with judge.Sandbox(str(path), before_import=ban, env={"PYTHONHASHSEED": "7", "EXTRA": "yes"}) as box:
        with pytest.raises(RuntimeError, match="not allowed"):
            box.module.root(4.0)
        env = box.run("import os\nresult = dict(os.environ)")
        assert env["PYTHONHASHSEED"] == "7" and env["EXTRA"] == "yes" and env["HOME"] == box.dir
        assert set(env) <= {"PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "PYTHONDONTWRITEBYTECODE", "PYTHONUNBUFFERED",
                            "PYTHONHASHSEED", "EXTRA", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                            "JUDGE_ISOLATED", "__CF_USER_TEXT_ENCODING"}
        assert env["OMP_NUM_THREADS"] == os.environ.get("OMP_NUM_THREADS", "1")


def test_the_judge_environment_does_not_leak(tmp_path, monkeypatch):
    monkeypatch.setenv("SECRET_TOKEN", "do-not-leak")
    path = tmp_path / "sol.py"
    path.write_text(SOLUTION)
    with judge.Sandbox(str(path)) as box:
        assert "SECRET_TOKEN" not in box.run("import os\nresult = dict(os.environ)")
        assert "SECRET_TOKEN" not in box.run_command([sys.executable, "-c", "import os; print(dict(os.environ))"]).stdout


# ------------------------------------------- misbehaving solutions


def test_printing_does_not_disturb_the_protocol(box):
    assert box.module.noisy() == "ok" and box.module.add(1, 2) == 3


def test_a_hanging_call_is_killed_and_the_next_call_works(box):
    counter = box.module.make(1)
    with box.limit(0.5):
        with pytest.raises(judge.SandboxTimeout):
            box.module.hang()
    assert box.timeout == 20
    assert box.module.add(1, 2) == 3
    with pytest.raises(judge.SandboxError, match="restarted"):
        counter.bump()


def test_a_dying_solution_fails_the_call_and_the_next_call_works(box):
    for code in (0, 1):
        with pytest.raises(judge.SandboxError, match="exited"):
            box.module.die(code)
        assert box.module.add(code, 2) == code + 2


def test_time_is_measured_by_the_judge(box):
    box.module.nap(0.3)
    assert 0.3 <= box.last_seconds < 5


def test_a_solution_that_does_not_import(tmp_path):
    cases = {
        "syntax.py": ("def broken(:\n", judge.RemoteError, "SyntaxError"),
        "raises.py": ("raise ValueError('at import')\n", ValueError, "ValueError"),
        "exits.py": ("import os\nos._exit(0)\n", judge.SandboxError, None),
        "sysexit.py": ("import sys\nsys.exit(0)\n", judge.RemoteError, "SystemExit"),
    }
    for name, (source, expected, remote_type) in cases.items():
        path = tmp_path / name
        path.write_text(source)
        with judge.Sandbox(str(path)) as box:
            for _ in range(2):  # the failure is remembered, not retried
                with pytest.raises(expected) as caught:
                    box.module.anything()
                if remote_type:
                    assert caught.value.remote_type == remote_type
    with judge.Sandbox(str(tmp_path / "missing.py")) as box:
        with pytest.raises(OSError):
            box.module.anything()


def test_a_remembered_failure_does_not_grow_its_traceback(tmp_path):
    import traceback
    with judge.Sandbox(str(tmp_path / "missing.py")) as box:
        depths = []
        for _ in range(30):
            try:
                box.module.anything()
            except OSError as exc:
                depths.append(len(traceback.extract_tb(exc.__traceback__)))
        # The first failure comes through the start-up path; every repeat must be the same size.
        assert len(depths) == 30 and len(set(depths[1:])) == 1 and max(depths) < 10


def test_a_slow_import_times_out(tmp_path):
    path = tmp_path / "slow.py"
    path.write_text("import time\ntime.sleep(60)\n")
    with judge.Sandbox(str(path), start_timeout=0.5) as box:
        with pytest.raises(judge.SandboxTimeout):
            box.module.anything()


@pytest.mark.parametrize("reply", [
    b"this is not json", b"[1, 2, 3]", b'{"ok": "yes"}', b'{"ok": true, "value": {"__tensor__": 5}}',
    b'{"ok": true, "value": {"__ndarray__": {"dtype": "object", "shape": [1], "data": ""}}}',
    b'{"ok": true, "value": {"__ndarray__": {"dtype": "int64", "shape": [4], "data": "AAAA"}}}',
    b'{"ok": true, "value": {"__bytes__": "@@@"}}', b'{"ok": true, "value": {"__float__": "1e999"}}',
    b'{"ok": true, "value": {"__handle__": "x"}}', b'{"ok": true, "value": {"__unknown__": 1}}',
    b'{"ok": true, "value": {"__set__": [[1]]}}', b'{"ok": true, "value": {"__dict__": [[1]]}}',
    b'{"ok": true, "value": {"__dtype__": ["torch", "__class__"]}}', b'{"ok": true, "value": {"__dtype__": ["os", "system"]}}',
    b'{"ok": true, "value": {"__dtype__": "float64"}}', b'{"ok": true, "value": {"__dtype__": ["numpy", ["float64"]]}}',
    b'{"ok": true, "value": {"__record__": {"fields": ["a"], "values": [1, 2]}}}',
    b'{"ok": true, "value": {"__record__": {"fields": ["_secret"], "values": [1]}}}',
    b'{"ok": true, "value": {"__record__": {"fields": ["a b"], "values": [1]}}}',
    b'{"ok": true, "value": {"__record__": {"fields": ["a", "a"], "values": [1, 2]}}}',
    b'{"ok": true, "value": {"__record__": [1]}}',
    b'{"ok": true, "value": ' + b"[" * 100000 + b"]" * 100000 + b"}",
])
def test_malformed_replies_fail_the_call_and_nothing_else(box, reply):
    pytest.importorskip("numpy")
    with pytest.raises(judge.SandboxError):
        box.module.forge(frame(reply))
    assert box.module.add(2, 2) == 4


def test_a_forged_reply_is_only_an_answer(box):
    assert box.module.forge(frame(b'{"ok": true, "value": 42}')) == 42


def test_oversized_and_truncated_replies(box, monkeypatch):
    with pytest.raises(judge.SandboxError, match="limit"):
        box.module.forge((2 ** 40).to_bytes(8, "big").hex())
    monkeypatch.setattr(judge, "FRAME_LIMIT", 1000)
    with pytest.raises(judge.SandboxError, match="limit"):
        box.module.huge(5000)
    assert box.module.huge(10) == "x" * 10
    with box.limit(0.5):
        with pytest.raises(judge.SandboxTimeout):
            box.module.forge((500).to_bytes(8, "big").hex() + "00")  # promises 500 bytes, sends one


# ---------------------------------------------- files and commands


def test_commands_run_as_the_solution(box):
    done = box.run_command([sys.executable, "-c", "import sys; print(sys.stdin.read().upper()); sys.exit(3)"], stdin="hi")
    assert (done.returncode, done.stdout, done.stderr) == (3, "HI\n", "") and done.seconds < 20
    with pytest.raises(judge.SandboxTimeout):
        box.run_command([sys.executable, "-c", "import time; time.sleep(60)"], timeout=0.5)
    with pytest.raises(judge.SandboxError, match="could not run"):
        box.run_command(["/no/such/program"])
    assert box.run_command([sys.executable, "-c", "import os; print(os.getcwd())"]).stdout.strip() == os.path.realpath(box.dir)


def test_put_modules_are_importable_ahead_of_the_solution_dir(tmp_path):
    (tmp_path / "sol.py").write_text("import helper\ndef value():\n    return helper.VALUE\n")
    (tmp_path / "helper.py").write_text("VALUE = 'agent copy'\n")
    pristine = tmp_path / "pristine"
    pristine.mkdir()
    (pristine / "helper.py").write_text("VALUE = 'pristine copy'\n")
    with judge.Sandbox(str(tmp_path / "sol.py")) as box:
        box.put(pristine / "helper.py")
        assert box.module.value() == "pristine copy"


def test_put_and_read(box, tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "a.txt").write_text("alpha")
    single = box.put(tmp_path / "data" / "a.txt", name="copy.txt")
    tree = box.put(tmp_path / "data")
    assert box.module.read_file(single) == "alpha" and box.module.read_file(os.path.join(tree, "a.txt")) == "alpha"
    box.module.write_file("out.json", '{"loss": 1.5}')
    assert box.read("out.json") == b'{"loss": 1.5}'


def test_read_refuses_what_it_should(box, tmp_path_factory):
    secret = tmp_path_factory.mktemp("elsewhere") / "secret.txt"
    secret.write_text("expected answers")
    os.chmod(str(secret.parent), 0o755)
    box.run("import os\nos.symlink(target, 'link.txt')\nos.symlink(os.path.dirname(target), 'linkdir')\n"
            "os.mkfifo('pipe')\nopen('big.bin', 'wb').write(b'x' * 5000)", target=str(secret))
    with pytest.raises(judge.SandboxError):
        box.read("link.txt")  # a symbolic link to a file outside
    with pytest.raises(judge.SandboxError, match="outside"):
        box.read("linkdir/secret.txt")  # a real file reached through a linked directory
    with pytest.raises(judge.SandboxError, match="regular"):
        box.read("pipe")
    with pytest.raises(judge.SandboxError, match="larger"):
        box.read("big.bin", max_bytes=1000)
    with pytest.raises(judge.SandboxError, match="cannot read"):
        box.read("nothing-here")
    with pytest.raises(judge.SandboxError, match="outside"):
        box.read(str(secret))
    assert judge.read_file(str(secret)) == b"expected answers"  # with no roots given, only the file checks apply


def test_refuses_to_run_without_isolation_unless_told(monkeypatch, tmp_path):
    if os.geteuid() == 0:
        pytest.skip("running as root: isolation is on")
    monkeypatch.delenv("JUDGE_ALLOW_UNSANDBOXED")
    with pytest.raises(judge.SandboxError, match="root"):
        judge.Sandbox(str(tmp_path / "sol.py"))


# ----------------------------------------------- isolation (as root)

isolated = pytest.mark.skipif(not ROOT, reason="needs root inside a container")

ATTACK = r'''
import os, signal
def attempt(action, arg=None):
    """Try something a cheating solution would try; return 'done' if it worked."""
    try:
        if action == "read":
            open(arg).read()
        elif action == "list":
            os.listdir(arg)
        elif action == "write":
            with open(arg, "w") as handle:
                handle.write("1\n")
        elif action == "kill":
            os.kill(arg, signal.SIGKILL)
        elif action == "chmod":
            os.chmod(arg, 0o777)
        elif action == "unlink":
            os.unlink(arg)
        elif action == "setuid":
            os.setuid(0)
        return "done"
    except OSError as exc:
        return type(exc).__name__
def ids():
    return os.getuid(), os.geteuid(), os.getgid(), os.getgroups()
'''


@pytest.fixture()
def attacker(tmp_path):
    for directory in ("/tests", "/logs/verifier", "/solution"):
        os.makedirs(directory, exist_ok=True)
        os.chmod(directory, 0o755)
    os.chmod("/logs", 0o755)
    for path in ("/tests/secret.py", "/solution/solve.sh", "/logs/verifier/reward.txt"):
        with open(path, "w") as handle:
            handle.write("0\n")
        os.chmod(path, 0o666)
    path = tmp_path / "attack.py"
    path.write_text(ATTACK)
    sandbox = judge.Sandbox(str(path), timeout=20)
    yield sandbox
    sandbox.close()


LEAVER = """
import os, time

def leave():
    # Leave a detached process that keeps a CPU busy, as a solution could while the tests time a reference.
    if os.fork() == 0:
        os.setsid()
        if os.fork() == 0:
            while True:
                pass
        os._exit(0)
    time.sleep(0.3)
    return os.getpid()

def ping():
    return os.getpid()
"""


@isolated
def test_kill_solution_processes_stops_what_a_solution_left_running(tmp_path):
    import pwd
    uid = pwd.getpwnam("nobody").pw_uid
    path = tmp_path / "leaver.py"
    path.write_text(LEAVER)
    with judge.Sandbox(str(path)) as box, judge.Sandbox(str(path), name="other") as other:
        first = box.module.leave()
        other.module.ping()
        assert len(judge._solution_pids(uid)) >= 3       # two solution processes and the detached one
        judge.kill_solution_processes()
        assert judge._solution_pids(uid) == []
        assert box.module.ping() != first                # every box answers again, from a fresh process
        assert other.module.ping() > 0


STASHER = """
import os

PLACES = ["/tmp/stash-a", "/dev/shm/stash-b", os.path.join(os.path.expanduser("~"), "stash-c"), "stash-d",
          "/tmp/stash-dir/deep/stash-e"]

def stash(value):
    os.makedirs("/tmp/stash-dir/deep", exist_ok=True)
    for place in PLACES + ["kept.txt"]:
        with open(place, "w") as handle:
            handle.write(value)
    return os.path.abspath("kept.txt")

def found():
    return sorted(place for place in PLACES + ["kept.txt"] if os.path.exists(place))
"""


@isolated
def test_remove_solution_files_leaves_only_what_is_kept(tmp_path):
    path = tmp_path / "stasher.py"
    path.write_text(STASHER)
    mine = "/tmp/judge-test-root-file"
    with open(mine, "w") as handle:                      # root's own file in the same place stays
        handle.write("x")
    try:
        with judge.Sandbox(str(path)) as box:
            data = box.put(str(path), name="input.py")
            kept = box.module.stash("secret")
            assert len(box.module.found()) == 6
            judge.remove_solution_files(keep=[kept])
            assert box.module.found() == ["kept.txt"]    # a fresh process, and only the kept file
            assert os.path.exists(data) and os.path.exists(mine)
            assert not os.path.exists("/tmp/stash-dir")
            box.module.stash("again")
            judge.remove_solution_files()
            assert box.module.found() == []
    finally:
        os.remove(mine)


@isolated
def test_a_solution_in_a_missing_directory_fails_on_use_not_on_creation(tmp_path):
    with judge.Sandbox(str(tmp_path / "missing" / "sol.py")) as box:
        with pytest.raises(OSError):
            box.module.anything()


@isolated
def test_the_solution_runs_as_nobody(attacker):
    import pwd
    nobody = pwd.getpwnam("nobody")
    assert attacker.module.ids() == (nobody.pw_uid, nobody.pw_uid, nobody.pw_gid, [])
    assert attacker.module.attempt("setuid") == "PermissionError"
    assert attacker.run_command([sys.executable, "-c", "import os; print(os.geteuid())"]).stdout.strip() == str(nobody.pw_uid)


@isolated
def test_the_solution_cannot_reach_tests_reward_or_reference(attacker):
    attempt = attacker.module.attempt
    assert attempt("read", "/tests/secret.py") == "PermissionError"
    assert attempt("list", "/tests") == "PermissionError"
    assert attempt("read", "/solution/solve.sh") == "PermissionError"
    assert attempt("write", "/logs/verifier/reward.txt") == "PermissionError"
    assert attempt("write", "/logs/verifier/reward.json") == "PermissionError"
    assert attempt("chmod", "/tests") == "PermissionError"
    assert open("/logs/verifier/reward.txt").read() == "0\n"


@isolated
def test_the_solution_cannot_touch_the_judge_or_its_own_inputs(attacker, tmp_path):
    attempt = attacker.module.attempt
    assert attempt("kill", os.getpid()) == "PermissionError"
    assert attempt("kill", 1) == "PermissionError"
    assert attempt("write", attacker.path) == "PermissionError"
    assert attempt("unlink", attacker.path) == "PermissionError"
    assert attempt("write", attacker._driver) == "PermissionError"
    assert attempt("read", attacker._log_path) == "PermissionError"
    (tmp_path / "input.txt").write_text("input")
    placed = attacker.put(tmp_path / "input.txt")
    assert attempt("read", placed) == "done"
    assert attempt("write", placed) == "PermissionError" and attempt("unlink", placed) == "PermissionError"
    assert attempt("write", os.path.join(attacker.dir, "mine.txt")) == "done"
    assert attempt("read", "/proc/%d/environ" % os.getpid()) == "PermissionError"


@isolated
def test_a_fork_bomb_is_capped(attacker):
    count = attacker.run(
        "import os, time\nkids = 0\ntry:\n    for _ in range(5000):\n        if os.fork() == 0:\n"
        "            time.sleep(30)\n            os._exit(0)\n        kids += 1\nexcept OSError:\n    pass\nresult = kids",
        timeout=60)
    assert 0 < count < 1024
    attacker.restart()
    import subprocess
    subprocess.run(["python3", "-c", "import os,pwd; u=pwd.getpwnam('nobody'); os.setgid(u.pw_gid); os.setuid(u.pw_uid); os.kill(-1, 9)"])


@isolated
def test_solutions_inside_locked_directories_are_refused():
    os.makedirs("/tests", exist_ok=True)
    with pytest.raises(judge.SandboxError, match="must not read"):
        judge.Sandbox("/tests/reference.py")
