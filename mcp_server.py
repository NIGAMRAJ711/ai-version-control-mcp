from typing import Optional, List, Dict, Any

from mcp.server import MCPServer

from engine.generator import CodeGenerator, try_run_python
from engine.version_manager import VersionManager

# Initialize MCP Server
mcp = MCPServer("AI Version Control")

# Initialize VersionManager
version_mgr = VersionManager()


@mcp.tool()
def generate_artifact(project_name: str, prompt: str) -> Dict[str, Any]:
    """
    Creates a new project if one doesn't exist by project_name, calls the LLM to generate code from prompt,
    attempts to execute it, saves it as root version (V1, parent_version_id=None), chunks and embeds it.
    Returns {project_id, version_id, ran_successfully, code, run_output}.
    """
    project = version_mgr.get_project_by_name(project_name)
    if not project:
        project = version_mgr.create_project(name=project_name)

    project_id = project["project_id"]

    generator = CodeGenerator()
    code = generator.generate_code(prompt)

    ran_succ, run_out = try_run_python(code)

    version = version_mgr.save_version(
        project_id=project_id,
        prompt_text=prompt,
        content=code,
        parent_version_id=None,
        ran_successfully=ran_succ,
        run_output=run_out
    )

    return {
        "project_id": project_id,
        "version_id": version["version_id"],
        "ran_successfully": ran_succ,
        "run_output": run_out,
        "code": code
    }


@mcp.tool()
def edit_artifact(
    project_id: str, instruction: str, base_version_id: Optional[str] = None
) -> Dict[str, Any]:
    """
    Edits an existing artifact. If base_version_id is omitted, edits from the latest version.
    If base_version_id is provided, creates a branch from that specific version.
    Restores base content, sends to LLM with instruction, saves as new version with parent_version_id set to base.
    Returns new version details.
    """
    if not base_version_id:
        latest = version_mgr.get_latest_version(project_id)
        if not latest:
            raise ValueError(f"No versions found for project ID '{project_id}'.")
        base_version_id = latest["version_id"]

    # Restore base version (hash verified)
    base_res = version_mgr.restore_version(base_version_id)
    base_content = base_res["content"]

    generator = CodeGenerator()
    new_code = generator.edit_code(base_content, instruction)

    ran_succ, run_out = try_run_python(new_code)

    version = version_mgr.save_version(
        project_id=project_id,
        prompt_text=instruction,
        content=new_code,
        parent_version_id=base_version_id,
        ran_successfully=ran_succ,
        run_output=run_out
    )

    return {
        "project_id": project_id,
        "version_id": version["version_id"],
        "parent_version_id": base_version_id,
        "ran_successfully": ran_succ,
        "run_output": run_out,
        "code": new_code
    }


@mcp.tool()
def restore_version(version_id: str) -> Dict[str, Any]:
    """
    Pure file read with SHA-256 integrity verification.
    NEVER calls an LLM. Recomputes file hash on disk and compares with DB content_hash.
    Returns {version_id, content, prompt_text, content_hash, verified}.
    """
    return version_mgr.restore_version(version_id)


@mcp.tool()
def list_versions(project_id: str) -> List[Dict[str, Any]]:
    """
    Returns every version for a project with its parent_version_id to allow reconstructing the branching tree.
    """
    return version_mgr.list_versions(project_id)


@mcp.tool()
def list_projects() -> List[Dict[str, Any]]:
    """
    Returns all projects with name, id, artifact type, last-modified time, and version count.
    Allows discovery of past work in brand-new sessions.
    """
    return version_mgr.list_projects()


@mcp.tool()
def search_history(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """
    Computes query embedding and compares cosine similarity against all stored chunk embeddings across all projects.
    Returns top-k most relevant past code chunks with context.
    """
    return version_mgr.search_history(query, top_k=top_k)


@mcp.tool()
def compare_versions(version_id_a: str, version_id_b: str) -> Dict[str, List[str]]:
    """
    Restores both versions, extracts chunks via AST, matches functions/classes by name,
    and returns {added, removed, changed, unchanged} lists.
    """
    return version_mgr.compare_versions(version_id_a, version_id_b)


if __name__ == "__main__":
    mcp.run()
