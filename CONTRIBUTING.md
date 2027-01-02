# Contributing to of2su2

Bug reports, test meshes and code are welcome. of2su2 is one file, `of2su2.py` (Python 3.10+, numpy), so it is easy to
read and change. You need neither OpenFOAM nor SU2 to run the tests.

## Report a problem

Open an issue with:

- the command and the summary it printed (the full report is `<mesh>.su2.json`);
- the OpenFOAM and SU2 versions, and the mesher;
- if you can share it, the mesh, or a small cut of it (see "Add a test mesh").

A summary that says `valid: NO` is always worth reporting.

## Set up and run the tests

```bash
git clone https://github.com/VaibhavHiwale/of2su2 && cd of2su2
pip install . pytest
python3 -m pytest -q tests/
```

The same tests run on GitHub for every push and pull request (Python 3.10 to 3.13). On the pull request, "Details" next to the
check, then "Summary", lists every test with its result; a failed test is also marked under "Files changed".

## What a change must keep

1. **All tests pass.** Do not loosen a test to make a change pass; explain in the pull request if a recorded value has to
   change.
2. **The output mesh is valid**: no element with volume ≤ 0, every face matched, volume sum = domain volume.
3. **Quality does not get worse** by SU2's own metrics (orthogonality, CV face aspect ratio, sub-volume ratio). Give the
   numbers before and after, including any that got worse.
4. **Cells SU2 can use stay as they are**, and meshes without the cells you changed give a byte-identical `.su2` file.
5. **Nothing is dropped silently**: patches, zones and interfaces are carried over or listed in the summary.
6. **The result does not depend on `--nproc`.**
7. **The code-style check passes**: `pip install ruff==0.16.9`, then `ruff check .`. It looks for syntax errors, unused or
   undefined names and stray whitespace.

To compare before and after, convert the same mesh with both versions and score both files:

```bash
python3 of2su2.py --check old.su2
python3 of2su2.py --check new.su2
```

If you have SU2, `su2/su2_mesh_quality.cfg` writes SU2's own numbers. Adapt its markers to your mesh, then compare with
`--check new.su2 --vtk flow.vtk`.

## Add a test with every fix or feature

The test should fail without your change. Use the smallest mesh that shows the problem.

### Add a test mesh

`testcases/motorbike_cells/extract.py` cuts named cells and their neighbours out of a larger mesh and writes them as a
small polyMesh (a few kB). Its `write_cut` function works for any OpenFOAM mesh. Run this in the repository folder:

```python
import sys
sys.path.insert(0, "testcases/motorbike_cells")
import of2su2
from extract import write_cut

mesh = of2su2.read_polymesh("path/to/case")
write_cut(mesh, [12345], "testcases/my_case")      # cell numbers
```

Then convert `testcases/my_case` in a new test in `tests/test_of2su2.py`. Only add meshes you are allowed to share.

## Use and credit existing work

Before writing a new algorithm, look for an existing one in papers, other converters and meshers. Name the source in the
code comment and in the credits table of `docs/METHOD.md`. Check the licence before copying code: of2su2 is GPL v3 or
later, and contributions are accepted under the same licence.

## Solver versions

Use a released OpenFOAM. For SU2, test on current `develop` if you can (it has fixes for problems found with of2su2 meshes
that v8.6.0 does not have) and give the commit; results on the latest release are also useful. The README lists the tested
versions.

## Issues and pull requests

Every change starts with an issue, also the maintainer's own:

1. Open an issue that says what is wrong or missing.
2. Make the change on a branch.
3. Open a pull request with "Closes #" and the issue number in its description. Merging it closes the issue.

Keep each pull request to one topic and fill in the template: the problem, the change, its regression test, and the numbers
before and after. Add a line to `CHANGELOG.md` under "Unreleased".

Everyone taking part follows the [code of conduct](CODE_OF_CONDUCT.md).
