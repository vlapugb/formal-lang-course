"""Generate the ANTLR parser for the graph query language (Task 11).

The ANTLR tool jar is obtained via ANTLeRinator (installed with Grammarinator),
so the only external requirement is a Java runtime.
Generated files are not stored in the repository.
"""

import subprocess

import antlerinator
import shared

GRAMMAR_DIR = shared.ROOT / "project" / "lang"
GRAMMAR = GRAMMAR_DIR / "GraphQuery.g4"
OUTPUT_DIR = GRAMMAR_DIR / "antlr"


def main():
    jar = antlerinator.default_antlr_jar_path()
    antlerinator.download(path=jar, lazy=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(
        [
            "java",
            "-jar",
            str(jar),
            "-Dlanguage=Python3",
            "-visitor",
            "-Xexact-output-dir",
            "-o",
            str(OUTPUT_DIR),
            str(GRAMMAR),
        ]
    )
    (OUTPUT_DIR / "__init__.py").touch()


if __name__ == "__main__":
    main()
