import os
import sys

# Ensure project root is in python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mcp_server import (
    generate_artifact,
    edit_artifact,
    restore_version,
    list_projects,
    search_history,
    compare_versions,
    version_mgr
)


def run_acceptance_test():
    print("=" * 60)
    print("RUNNING ACCEPTANCE TEST SUITE FOR AI VERSION CONTROL MCP SERVER")
    print("=" * 60)

    # 1. generate_artifact("email_validator", "create a function to validate emails")
    print("\n[Step 1] Calling generate_artifact('email_validator', 'create a function to validate emails')...")
    gen_res = generate_artifact("email_validator", "create a function to validate emails")
    print("Result:", gen_res)

    project_id = gen_res["project_id"]
    v1_id = gen_res["version_id"]
    v1_code = gen_res["code"]

    assert project_id is not None, "project_id must not be None"
    assert v1_id is not None, "version_id must not be None"
    assert v1_code is not None and len(v1_code) > 0, "generated code must not be empty"
    print(f"✓ Step 1 Passed: project_id={project_id}, version_id={v1_id}")

    # 2. edit_artifact(project_id, "add a check for domain existence")
    print("\n[Step 2] Calling edit_artifact(project_id, 'add a check for domain existence')...")
    edit_res = edit_artifact(project_id, "add a check for domain existence")
    print("Result:", edit_res)

    v2_id = edit_res["version_id"]
    parent_id = edit_res["parent_version_id"]

    assert v2_id is not None, "v2 version_id must not be None"
    assert parent_id == v1_id, f"Expected parent_version_id={v1_id}, got {parent_id}"
    print(f"✓ Step 2 Passed: v2_id={v2_id}, parent_version_id={parent_id}")

    # 3. restore_version(<first version_id>)
    print(f"\n[Step 3] Calling restore_version('{v1_id}')...")
    restore_res = restore_version(v1_id)
    print("Result keys:", list(restore_res.keys()))

    restored_content = restore_res["content"]
    verified = restore_res["verified"]

    # Non-negotiable guarantee check: byte-for-byte identical
    assert restored_content == v1_code, f"Restored content differs from original!\nOriginal:\n{v1_code}\n\nRestored:\n{restored_content}"
    assert restored_content.encode('utf-8') == v1_code.encode('utf-8'), "Byte representation mismatch!"
    assert verified is True, "verified flag must be True"

    print("✓ Step 3 Passed: Byte-for-byte identical match confirmed! Verified == True.")

    # 4. list_projects()
    print("\n[Step 4] Calling list_projects()...")
    projects = list_projects()
    print("Projects returned:", projects)

    found_proj = next((p for p in projects if p["project_id"] == project_id), None)
    assert found_proj is not None, f"Project {project_id} not found in list_projects()"
    assert found_proj["version_count"] >= 2, f"Expected version_count >= 2, got {found_proj['version_count']}"
    print(f"✓ Step 4 Passed: Found project '{found_proj['name']}' with {found_proj['version_count']} versions.")

    # 5. compare_versions(<v1>, <v2>)
    print(f"\n[Step 5] Calling compare_versions('{v1_id}', '{v2_id}')...")
    diff_res = compare_versions(v1_id, v2_id)
    print("Diff Result:", diff_res)

    assert "added" in diff_res, "Diff result must contain 'added'"
    assert "changed" in diff_res or "added" in diff_res, "Diff must contain added or changed functions"
    print("✓ Step 5 Passed: Version comparison correctly bucketed code chunks!")

    # 6. Additional Integrity check: Tampering detection test
    print("\n[Bonus Test] Testing hash tampering detection...")
    v1_record = version_mgr.get_version(v1_id)
    snapshot_path = v1_record["file_path"]

    with open(snapshot_path, "r") as f:
        original_disk_content = f.read()

    with open(snapshot_path, "w") as f:
        f.write(original_disk_content + "\n# Tampered line")

    tamper_detected = False
    try:
        restore_version(v1_id)
    except ValueError as e:
        tamper_detected = True
        print("Successfully caught expected integrity error:", e)
    finally:
        with open(snapshot_path, "w") as f:
            f.write(original_disk_content)

    assert tamper_detected is True, "restore_version failed to detect file tampering!"
    print("✓ Tampering detection test passed!")

    # 7. Additional Test: RAG Search History
    print("\n[Bonus Test] Testing search_history RAG retrieval...")
    search_res = search_history("domain check")
    print(f"Search results for 'domain check' (top {len(search_res)}):")
    for s in search_res:
        print(f" - Chunk: {s.get('name')} | Score: {s.get('similarity_score')} | Project: {s.get('project_name')}")
    assert len(search_res) > 0, "search_history must return results"
    print("✓ Search history RAG test passed!")

    print("\n" + "=" * 60)
    print("ALL ACCEPTANCE TESTS PASSED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    run_acceptance_test()
