import shutil
import tempfile
import pytest

from engine.chunker import extract_chunks, compare_chunks
from engine.generator import clean_code_fences, try_run_python
from engine.memory import cosine_similarity
from engine.version_manager import VersionManager


@pytest.fixture
def temp_manager():
    temp_dir = tempfile.mkdtemp()
    vm = VersionManager(base_dir=temp_dir)
    yield vm
    shutil.rmtree(temp_dir)


def test_clean_code_fences():
    raw1 = "```python\ndef foo(): pass\n```"
    assert clean_code_fences(raw1) == "def foo(): pass"

    raw2 = "```\nprint('hello')\n```"
    assert clean_code_fences(raw2) == "print('hello')"

    raw3 = "def bar(): pass"
    assert clean_code_fences(raw3) == "def bar(): pass"


def test_try_run_python():
    code_pass = "print('OK')"
    succ, out = try_run_python(code_pass)
    assert succ is True
    assert "OK" in out

    code_fail = "raise RuntimeError('Boom')"
    succ_f, out_f = try_run_python(code_fail)
    assert succ_f is False
    assert "Boom" in out_f


def test_ast_chunker():
    code = (
        "import os\n\n"
        "def fn1():\n"
        "    return 1\n\n"
        "class MyClass:\n"
        "    def method(self):\n"
        "        pass\n"
    )
    chunks = extract_chunks(code)
    names = {c["name"] for c in chunks}
    assert "fn1" in names
    assert "MyClass" in names
    assert "module_level" in names


def test_chunk_diffing():
    code_a = "def f1(): return 1\ndef f2(): return 2"
    code_b = "def f1(): return 10\ndef f3(): return 3"

    chunks_a = extract_chunks(code_a)
    chunks_b = extract_chunks(code_b)

    diff = compare_chunks(chunks_a, chunks_b)
    assert "f3" in diff["added"]
    assert "f2" in diff["removed"]
    assert "f1" in diff["changed"]


def test_version_manager_flow(temp_manager):
    proj = temp_manager.create_project("test_project")
    p_id = proj["project_id"]

    # Save V1
    v1_content = "def hello(): print('v1')"
    v1 = temp_manager.save_version(p_id, "prompt 1", v1_content)
    v1_id = v1["version_id"]

    # Save V2 (branched off V1)
    v2_content = "def hello(): print('v2')\ndef world(): pass"
    v2 = temp_manager.save_version(p_id, "prompt 2", v2_content, parent_version_id=v1_id)
    v2_id = v2["version_id"]

    # Restore V1 (hash verified)
    res_v1 = temp_manager.restore_version(v1_id)
    assert res_v1["content"] == v1_content
    assert res_v1["verified"] is True

    # List versions
    versions = temp_manager.list_versions(p_id)
    assert len(versions) == 2
    assert versions[1]["parent_version_id"] == v1_id

    # Compare versions
    diff = temp_manager.compare_versions(v1_id, v2_id)
    assert "world" in diff["added"]
    assert "hello" in diff["changed"]


def test_hash_tamper_detection(temp_manager):
    proj = temp_manager.create_project("tamper_test")
    p_id = proj["project_id"]

    content = "def original(): pass"
    v = temp_manager.save_version(p_id, "p", content)
    v_id = v["version_id"]

    file_path = v["file_path"]
    with open(file_path, "w") as f:
        f.write("def tampered(): pass")

    with pytest.raises(ValueError, match="Integrity check failed"):
        temp_manager.restore_version(v_id)


def test_memory_cosine_similarity():
    vec_a = [1.0, 0.0, 0.0]
    vec_b = [1.0, 0.0, 0.0]
    vec_c = [0.0, 1.0, 0.0]

    assert pytest.approx(cosine_similarity(vec_a, vec_b)) == 1.0
    assert pytest.approx(cosine_similarity(vec_a, vec_c)) == 0.0
