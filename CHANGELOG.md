# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Code of conduct (Contributor Covenant 1.4).
- Tet-wedge cells on a wall (2 triangles + 2 quads) become one pyramid, without an added point, where the added point would be
  poor in SU2 (orthogonality below 20°). OpenFOAM motorBike tutorial mesh: 4,437 → 2,861 poor points, highest CV face aspect
  ratio 37,223 → 10,614. Switched off by `--no-patterns`.
- Other thin wall cells (mostly 2 triangles + 4 quads, or 2 triangles + 1 quad + 2 pentagons) are split from one of their own corners,
  without an added point, under the same condition. motorBike mesh: 2,861 → 1,776 poor points, points with CV face aspect ratio
  above 100: 1,965 → 958. Switched off by `--no-patterns`.
- Code-style check (ruff) on every push and pull request.
- Report of what SU2's wall functions see at each wall point: direction and distance of the point SU2 uses.
- Zero-thickness walls in the OpenFOAM mesh (two wall faces with the same points) are counted and reported.
- Examples: snappyHexMesh blade mesh, two-zone rotor, OpenFOAM motorBike tutorial.
- GitHub shows every regression test with its result for each push and pull request.
- Contributor guide, issue forms, pull request template, this changelog, and a list of tested OpenFOAM and SU2 versions.

### Changed
- Report key `boundary_faces_fixed_by_relabel` is now `boundary_elements_relabelled`.
- `--tri-interface` is only needed for SU2 v8.6.0 and older: SU2 develop runs `WEIGHTED_AVERAGE` on quadrilateral interfaces.

### Fixed
- Cells without a valid centre point (for example a tetrahedron with hanging nodes moved off its edges) are split so that they
  and their neighbours stay valid.
- A wall polygon is no longer cut into a triangle that another wall face already holds.
- Boundary triangles that SU2 would flip are corrected, as boundary quads already were.
- The boundary-face check uses the same element as SU2 (the first in file order that holds the face).
- CV face aspect ratio at zero-thickness walls now equals SU2's value.
- A worker process that dies no longer hangs the conversion.

## [1.0.1] - 2026-11-11

### Added
- `pip install of2su2` and the `of2su2` command; automatic tests on Python 3.10 to 3.13; citation file.

## [1.0.0] - 2026-11-11

First public release.

[Unreleased]: https://github.com/VaibhavHiwale/of2su2/compare/v1.0.1...HEAD
[1.0.1]: https://github.com/VaibhavHiwale/of2su2/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/VaibhavHiwale/of2su2/releases/tag/v1.0.0
