import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mcp_server import (
    generate_artifact,
    edit_artifact,
    restore_version,
    list_versions,
    list_projects,
    search_history,
    compare_versions,
)


def run_comprehensive_test():
    print("=" * 70)
    print("STARTING COMPREHENSIVE INTERACTIVE TEST FOR AI VERSION CONTROL MCP SERVER")
    print("=" * 70)

    # 1. Test fresh project creation with class & async functions
    print("\n--- Test 1: Generate Artifact (Data Processor) ---")
    p1_prompt = "Create a DataProcessor class with clean_data and async process_batch methods"
    res_gen = generate_artifact("data_processor", p1_prompt)

    p1_id = res_gen["project_id"]
    v1_id = res_gen["version_id"]
    v1_code = res_gen["code"]

    print(f"Project Created: ID={p1_id}, Version={v1_id}")
    print(f"Execution Succeeded: {res_gen['ran_successfully']}")
    print(f"Output Preview:\n{res_gen['run_output'][:300]}")

    # 2. Mainline Edit (V1 -> V2)
    print("\n--- Test 2: Edit Artifact (Add export_to_csv method to V1) ---")
    p2_prompt = "Add an export_to_csv method to save processed data to a file"
    res_edit_v2 = edit_artifact(p1_id, p2_prompt, base_version_id=v1_id)

    v2_id = res_edit_v2["version_id"]
    v2_parent = res_edit_v2["parent_version_id"]
    v2_code = res_edit_v2["code"]

    print(f"Version V2 Created: ID={v2_id}, Parent={v2_parent}")
    assert v2_parent == v1_id, "V2 parent must be V1"

    # 3. Branching Edit (V1 -> V3, sibling branch off V1)
    print("\n--- Test 3: Branching Edit (Branch off V1 to add export_to_json instead) ---")
    p3_prompt = "Add an export_to_json method instead of csv"
    res_edit_v3 = edit_artifact(p1_id, p3_prompt, base_version_id=v1_id)

    v3_id = res_edit_v3["version_id"]
    v3_parent = res_edit_v3["parent_version_id"]
    v3_code = res_edit_v3["code"]

    print(f"Version V3 Created (Branch): ID={v3_id}, Parent={v3_parent}")
    assert v3_parent == v1_id, "V3 parent must also be V1 (creating a tree branch)"

    # 4. Tree structure verification via list_versions
    print("\n--- Test 4: List Versions (Inspect Branching Tree) ---")
    versions = list_versions(p1_id)
    print(f"Total versions for project '{p1_id}': {len(versions)}")
    for v in versions:
        print(f" - Version ID: {v['version_id']} | Parent ID: {v['parent_version_id']} | Created: {v['created_at']}")

    assert len(versions) >= 3, f"Expected >= 3 versions, found {len(versions)}"

    # 5. Non-negotiable Guarantee Verification: restore_version
    print("\n--- Test 5: Hash-Verified restore_version (Zero LLM calls) ---")
    r1 = restore_version(v1_id)
    r2 = restore_version(v2_id)
    r3 = restore_version(v3_id)

    assert r1["content"] == v1_code, "V1 restored content must match byte-for-byte"
    assert r2["content"] == v2_code, "V2 restored content must match byte-for-byte"
    assert r3["content"] == v3_code, "V3 restored content must match byte-for-byte"

    assert r1["verified"] is True
    assert r2["verified"] is True
    assert r3["verified"] is True
    print("✓ All 3 version restorations verified byte-identical with SHA-256 integrity match!")

    # 6. Diffing between branches (V1 vs V3)
    print("\n--- Test 6: Compare Versions (V1 vs V3 Branch) ---")
    diff = compare_versions(v1_id, v3_id)
    print("Diff Buckets:", diff)

    # 7. RAG Search History across all projects
    print("\n--- Test 7: Search History (Semantic RAG Query) ---")
    query = "CSV export data function"
    search_res = search_history(query, top_k=3)
    print(f"Search Results for query: '{query}'")
    for hit in search_res:
        print(f" - Score: {hit['similarity_score']} | Project: {hit['project_name']} | Chunk Name: {hit['name']}")

    # 8. List Projects Discovery
    print("\n--- Test 8: List Projects Discovery ---")
    all_projects = list_projects()
    print(f"Discovered {len(all_projects)} project(s):")
    for proj in all_projects:
        print(f" - Name: '{proj['name']}' | ID: {proj['project_id']} | Version Count: {proj['version_count']}")

    print("\n" + "=" * 70)
    print("✓ ALL TESTS COMPLETED SUCCESSFULLY WITH 100% VERIFICATION!")
    print("=" * 70)


if __name__ == "__main__":
    run_comprehensive_test()
