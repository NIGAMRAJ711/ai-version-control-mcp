import os
import sqlite3
import hashlib
import uuid
import json
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional

from engine.chunker import extract_chunks, compare_chunks
from engine.memory import _embed, search_chunks


def get_timestamp() -> str:
    """Returns current UTC timestamp in ISO 8601 format."""
    return datetime.now(timezone.utc).isoformat()


class VersionManager:
    """
    Manages SQLite storage and standalone file snapshots.
    Acts as the single source of truth for projects, versions, and chunks.
    """

    def __init__(self, base_dir: Optional[str] = None):
        if base_dir is None:
            base_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "storage")

        self.base_dir = base_dir
        self.db_path = os.path.join(self.base_dir, "db.sqlite")
        self.versions_dir = os.path.join(self.base_dir, "versions")

        os.makedirs(self.base_dir, exist_ok=True)
        os.makedirs(self.versions_dir, exist_ok=True)

        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self):
        """Initializes SQLite database tables as per schema definition."""
        with self._get_connection() as conn:
            cursor = conn.cursor()

            cursor.execute("""
            CREATE TABLE IF NOT EXISTS projects (
                project_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                artifact_type TEXT NOT NULL,
                file_extension TEXT NOT NULL,
                created_at TEXT NOT NULL,
                last_modified TEXT NOT NULL
            );
            """)

            cursor.execute("""
            CREATE TABLE IF NOT EXISTS versions (
                version_id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL REFERENCES projects(project_id),
                parent_version_id TEXT REFERENCES versions(version_id),
                prompt_text TEXT NOT NULL,
                file_path TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                ran_successfully INTEGER,
                run_output TEXT,
                created_at TEXT NOT NULL
            );
            """)

            cursor.execute("""
            CREATE TABLE IF NOT EXISTS version_chunks (
                chunk_id TEXT PRIMARY KEY,
                version_id TEXT NOT NULL REFERENCES versions(version_id),
                chunk_type TEXT NOT NULL,
                name TEXT,
                line_start INTEGER,
                line_end INTEGER,
                content TEXT NOT NULL,
                embedding BLOB
            );
            """)

            conn.commit()

    def create_project(self, name: str, artifact_type: str = "python", file_extension: str = "py") -> Dict[str, Any]:
        """Creates a new project record."""
        existing = self.get_project_by_name(name)
        if existing:
            return existing

        project_id = f"proj_{uuid.uuid4().hex[:8]}"
        now = get_timestamp()

        with self._get_connection() as conn:
            conn.execute(
                "INSERT INTO projects (project_id, name, artifact_type, file_extension, created_at, last_modified) VALUES (?, ?, ?, ?, ?, ?)",
                (project_id, name, artifact_type, file_extension, now, now)
            )
            conn.commit()

        return self.get_project(project_id)

    def get_project(self, project_id: str) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            row = conn.execute("SELECT * FROM projects WHERE project_id = ?", (project_id,)).fetchone()
            return dict(row) if row else None

    def get_project_by_name(self, name: str) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            row = conn.execute("SELECT * FROM projects WHERE name = ?", (name,)).fetchone()
            return dict(row) if row else None

    def list_projects(self) -> List[Dict[str, Any]]:
        """
        Returns all projects with project details and version count.
        """
        with self._get_connection() as conn:
            rows = conn.execute("""
                SELECT p.*, COUNT(v.version_id) AS version_count
                FROM projects p
                LEFT JOIN versions v ON p.project_id = v.project_id
                GROUP BY p.project_id
                ORDER BY p.last_modified DESC
            """).fetchall()
            return [dict(row) for row in rows]

    def save_version(
        self,
        project_id: str,
        prompt_text: str,
        content: str,
        parent_version_id: Optional[str] = None,
        ran_successfully: Optional[bool] = None,
        run_output: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Saves a new full file snapshot, records metadata in SQLite, chunks content, and generates embeddings.
        """
        project = self.get_project(project_id)
        if not project:
            raise ValueError(f"Project with ID '{project_id}' does not exist.")

        # Compute SHA-256 hash of content
        content_bytes = content.encode('utf-8')
        content_hash = hashlib.sha256(content_bytes).hexdigest()

        version_id = f"v_{uuid.uuid4().hex[:8]}"
        file_ext = project["file_extension"].lstrip(".")

        project_version_dir = os.path.join(self.versions_dir, project_id)
        os.makedirs(project_version_dir, exist_ok=True)

        file_name = f"{version_id}.{file_ext}"
        file_path = os.path.join(project_version_dir, file_name)

        # Write complete, standalone file snapshot
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)

        now = get_timestamp()

        ran_succ_int = 1 if ran_successfully is True else (0 if ran_successfully is False else None)

        with self._get_connection() as conn:
            # Insert version record
            conn.execute(
                """
                INSERT INTO versions (
                    version_id, project_id, parent_version_id, prompt_text, file_path, content_hash, ran_successfully, run_output, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (version_id, project_id, parent_version_id, prompt_text, file_path, content_hash, ran_succ_int, run_output, now)
            )

            # Update project last_modified timestamp
            conn.execute(
                "UPDATE projects SET last_modified = ? WHERE project_id = ?",
                (now, project_id)
            )

            # Chunk and embed
            chunks = extract_chunks(content)
            for chunk in chunks:
                chunk_id = f"chk_{uuid.uuid4().hex[:8]}"
                embedding = _embed(chunk["content"])
                embedding_json = json.dumps(embedding)

                conn.execute(
                    """
                    INSERT INTO version_chunks (
                        chunk_id, version_id, chunk_type, name, line_start, line_end, content, embedding
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (chunk_id, version_id, chunk["chunk_type"], chunk.get("name"), chunk["line_start"], chunk["line_end"], chunk["content"], embedding_json)
                )

            conn.commit()

        return self.get_version(version_id)

    def restore_version(self, version_id: str) -> Dict[str, Any]:
        """
        PURE FILE READ with SHA-256 hash verification.
        NEVER calls an LLM. Recomputes file hash on disk and compares with recorded hash.
        Raises ValueError on hash mismatch.
        """
        version = self.get_version(version_id)
        if not version:
            raise ValueError(f"Version '{version_id}' not found.")

        file_path = version["file_path"]
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Snapshot file for version '{version_id}' missing at path: {file_path}")

        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        recomputed_hash = hashlib.sha256(content.encode('utf-8')).hexdigest()
        expected_hash = version["content_hash"]

        if recomputed_hash != expected_hash:
            raise ValueError(
                f"Integrity check failed for version {version_id}! "
                f"Expected hash {expected_hash}, but found {recomputed_hash} on disk."
            )

        return {
            "version_id": version_id,
            "project_id": version["project_id"],
            "parent_version_id": version["parent_version_id"],
            "content": content,
            "prompt_text": version["prompt_text"],
            "content_hash": expected_hash,
            "verified": True,
            "ran_successfully": bool(version["ran_successfully"]) if version["ran_successfully"] is not None else None,
            "run_output": version["run_output"],
            "created_at": version["created_at"]
        }

    def get_version(self, version_id: str) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            row = conn.execute("SELECT * FROM versions WHERE version_id = ?", (version_id,)).fetchone()
            return dict(row) if row else None

    def get_latest_version(self, project_id: str) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM versions WHERE project_id = ? ORDER BY created_at DESC LIMIT 1",
                (project_id,)
            ).fetchone()
            return dict(row) if row else None

    def list_versions(self, project_id: str) -> List[Dict[str, Any]]:
        """Returns all versions for a project including parent_version_id for tree reconstruction."""
        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM versions WHERE project_id = ? ORDER BY created_at ASC",
                (project_id,)
            ).fetchall()
            return [dict(row) for row in rows]

    def get_version_chunks(self, version_id: str) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM version_chunks WHERE version_id = ?",
                (version_id,)
            ).fetchall()
            return [dict(row) for row in rows]

    def search_history(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        RAG search: fetches all chunk embeddings across ALL projects, ranks by cosine similarity.
        """
        with self._get_connection() as conn:
            rows = conn.execute("""
                SELECT c.*, v.project_id, v.prompt_text, p.name AS project_name
                FROM version_chunks c
                JOIN versions v ON c.version_id = v.version_id
                JOIN projects p ON v.project_id = p.project_id
            """).fetchall()

            all_chunks = [dict(row) for row in rows]

        return search_chunks(query, all_chunks, top_k=top_k)

    def compare_versions(self, version_id_a: str, version_id_b: str) -> Dict[str, List[str]]:
        """
        Restores both versions, extracts chunks via ast, matches by name, and returns {added, removed, changed, unchanged}.
        """
        chunks_a = self.get_version_chunks(version_id_a)
        chunks_b = self.get_version_chunks(version_id_b)

        if not chunks_a:
            res_a = self.restore_version(version_id_a)
            chunks_a = extract_chunks(res_a["content"])

        if not chunks_b:
            res_b = self.restore_version(version_id_b)
            chunks_b = extract_chunks(res_b["content"])

        return compare_chunks(chunks_a, chunks_b)
