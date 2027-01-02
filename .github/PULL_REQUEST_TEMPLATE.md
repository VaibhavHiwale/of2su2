<!-- One topic per pull request. See CONTRIBUTING.md. -->

Closes #<!-- issue number -->

## Problem
<!-- What is wrong or missing, and on which mesh. -->

## Change
<!-- What the code does now. Name the source of any existing algorithm used, and its licence. -->

## Regression test
<!-- The test added in tests/test_of2su2.py. It must fail without this change. -->

## Before and after
<!-- From `of2su2 --check`. List everything that got worse too. -->

| | before | after |
|---|---|---|
| valid | | |
| points below 20° | | |
| lowest orthogonality | | |
| highest CV face aspect ratio | | |
| highest sub-volume ratio | | |

## Checks
- [ ] all tests pass (`python3 -m pytest -q tests/`)
- [ ] the code-style check passes (`ruff check .`)
- [ ] meshes without the changed cells give a byte-identical `.su2` file
- [ ] OpenFOAM and SU2 versions used:
