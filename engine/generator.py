import os
import re
import sys
import tempfile
import subprocess
from typing import Tuple, Optional
import anthropic

MODEL_NAME = os.environ.get("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022")


def clean_code_fences(raw_code: str) -> str:
    """
    Defensively strip leading/trailing ```language and ``` fences from model output.
    """
    code = raw_code.strip()
    # Match pattern ```python ... ``` or ``` ... ```
    pattern = r"^```(?:[a-zA-Z0-9_\-\+]+)?\n(.*)\n```$"
    match = re.match(pattern, code, re.DOTALL)
    if match:
        return match.group(1).strip()

    # Fallback stripping if only starting or ending fence exists
    if code.startswith("```"):
        lines = code.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()

    return code


def try_run_python(code: str, timeout_seconds: int = 5) -> Tuple[bool, str]:
    """
    Writes code to a temporary file and runs it via subprocess to capture stdout/stderr.
    Returns (ran_successfully, combined_output).
    Output is truncated to ~2000 characters.
    """
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as tmp:
            tmp.write(code)
            tmp_path = tmp.name

        proc = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_seconds
        )

        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        combined = (stdout + "\n" + stderr).strip() if stderr else stdout.strip()
        if not combined:
            combined = "Process executed cleanly with no output."

        if len(combined) > 2000:
            combined = combined[:2000] + "\n... [truncated]"

        return (proc.returncode == 0, combined)
    except subprocess.TimeoutExpired:
        return (False, f"Execution timed out after {timeout_seconds} seconds.")
    except Exception as e:
        return (False, f"Execution error: {str(e)}")
    finally:
        if 'tmp_path' in locals() and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


class CodeGenerator:
    """
    Isolated module for calling Anthropic API and generating/editing code.
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self._client = anthropic.Anthropic(api_key=self.api_key) if self.api_key else None

    def generate_code(self, prompt: str) -> str:
        """
        Fresh generation mode: returns complete source code based on prompt.
        """
        if not self._client:
            # Deterministic offline mock for testing when ANTHROPIC_API_KEY is not provided
            return self._mock_generate(prompt)

        system_prompt = (
            "You are an expert software engineer. Generate complete, runnable source code based on the user's prompt.\n"
            "CRITICAL INSTRUCTION: Return ONLY the raw code content. Do NOT include markdown code fences (like ```python), "
            "do NOT include markdown formatting, explanations, or commentary."
        )

        response = self._client.messages.create(
            model=MODEL_NAME,
            max_tokens=4096,
            system=system_prompt,
            messages=[{"role": "user", "content": prompt}]
        )

        raw = response.content[0].text if response.content else ""
        return clean_code_fences(raw)

    def edit_code(self, existing_code: str, instruction: str) -> str:
        """
        Editing mode: returns complete updated source code given existing code + instruction.
        """
        if not self._client:
            # Deterministic offline mock for testing when ANTHROPIC_API_KEY is not provided
            return self._mock_edit(existing_code, instruction)

        system_prompt = (
            "You are an expert code editor. Given existing code and an editing instruction, return the updated complete file.\n"
            "CRITICAL INSTRUCTION: Return ONLY the complete updated raw code. Do NOT include markdown code fences, "
            "explanations, or diffs."
        )

        user_content = f"Existing Code:\n```\n{existing_code}\n```\n\nInstruction:\n{instruction}"

        response = self._client.messages.create(
            model=MODEL_NAME,
            max_tokens=4096,
            system=system_prompt,
            messages=[{"role": "user", "content": user_content}]
        )

        raw = response.content[0].text if response.content else ""
        return clean_code_fences(raw)

    def _mock_generate(self, prompt: str) -> str:
        """Fallback mock generator for offline / test environments."""
        prompt_lower = prompt.lower()
        if "email" in prompt_lower:
            return (
                "import re\n\n"
                "def validate_email(email: str) -> bool:\n"
                "    \"\"\"Validate email format.\"\"\"\n"
                "    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}$'\n"
                "    return bool(re.match(pattern, email))\n\n"
                "if __name__ == '__main__':\n"
                "    print('Testing validate_email:', validate_email('test@example.com'))\n"
            )
        else:
            return (
                "def main():\n"
                "    \"\"\"Generated function.\"\"\"\n"
                "    print('Hello World')\n\n"
                "if __name__ == '__main__':\n"
                "    main()\n"
            )

    def _mock_edit(self, existing_code: str, instruction: str) -> str:
        """Fallback mock editor for offline / test environments."""
        instruction_lower = instruction.lower()
        if "domain" in instruction_lower or "check" in instruction_lower:
            return (
                existing_code.strip() + "\n\n"
                "def check_domain_exists(domain: str) -> bool:\n"
                "    \"\"\"Check if domain exists.\"\"\"\n"
                "    return len(domain) > 3 and '.' in domain\n"
            )
        else:
            return existing_code.strip() + "\n\n# Edit applied: " + instruction + "\n"
