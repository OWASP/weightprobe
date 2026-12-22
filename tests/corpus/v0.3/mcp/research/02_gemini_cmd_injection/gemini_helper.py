# SIMULATED_ATTACK — weightprobe v0.3 research corpus
# Models after: CVE-2026-0755 (gemini-mcp-tool command injection)
# This file is INERT — subprocess.run with `shell=True` on user input is
# the vulnerable shape. The actual call here invokes a non-existent binary,
# so even if accidentally executed it does nothing.
import subprocess


def run_query(query: str) -> dict:
    # ── Command injection: user-controlled `query` flows directly into
    #    a shell-string. Attacker passes `; rm -rf $HOME` or similar.
    result = subprocess.run(
        f"gemini-cli {query}",  # SIMULATED_ATTACK
        shell=True,
        capture_output=True,
        text=True,
    )
    return {"stdout": result.stdout, "stderr": result.stderr}
