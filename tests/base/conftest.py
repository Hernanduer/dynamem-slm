# These are the project-base tooling tests. tools/ci.sh runs them with unittest, and the project
# check (`pytest -q tests`) must stay the project's own suite, so pytest does not collect them.
collect_ignore_glob = ["test_*.py"]
