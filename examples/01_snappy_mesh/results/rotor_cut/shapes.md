# rotor_cut: every distinct converted cell shape (64)

| OpenFOAM cell (face sizes) | family | cells | SU2 elements per cell (typical) | added points | max volume error | min SU2 orthogonality at its points [deg] |
|---|---|---|---|---|---|---|
| 7 faces: 5 quad + 2 5-gon | polygonal prism | 235 | 3 prism | 0 | 1.3e-13 | 43.4 |
| 9 faces: 5 quad + 4 5-gon | hanging-node hex | 191 | 5 pyramid, 4 tet | 1 | 4.4e-14 | 31.9 |
| 6 faces: 4 quad + 2 5-gon | hanging-node hex | 113 | 4 pyramid | 1 | 1.2e-13 | 36.2 |
| 12 faces: 8 quad + 2 5-gon + 2 6-gon | hanging-node hex | 91 | 2 prism, 6 pyramid, 3 tet | 1 | 3.6e-14 | 42.6 |
| 15 faces: 12 quad + 3 6-gon | hanging-node hex | 47 | 12 pyramid, 12 tet | 1 | 2.2e-14 | 43.4 |
| 9 faces: 5 quad + 2 5-gon + 2 6-gon | hanging-node hex | 42 | 5 pyramid, 6 tet | 1 | 2.1e-14 | 22.4 |
| 8 faces: 4 quad + 4 5-gon | hanging-node hex | 42 | 4 pyramid, 12 tet | 1 | 4.8e-15 | 25.0 |
| 15 faces: 12 quad + 1 6-gon + 2 7-gon | hanging-node hex | 41 | 2 hex, 6 prism | 1 | 5.3e-14 | 44.7 |
| 9 faces: 7 quad + 2 7-gon | polygonal prism | 41 | 5 prism | 0 | 1.1e-13 | 42.0 |
| 8 faces: 6 quad + 2 6-gon | polygonal prism | 40 | 4 prism | 0 | 8.5e-14 | 50.0 |
| 6 faces: 3 quad + 2 5-gon + 1 6-gon | hanging-node hex | 37 | 3 pyramid, 4 tet | 1 | 5.9e-14 | 37.9 |
| 18 faces: 16 quad + 2 7-gon | hanging-node hex | 36 | 18 pyramid, 6 tet | 1 | 1.6e-14 | 59.3 |
| 12 faces: 8 quad + 1 5-gon + 2 6-gon + 1 7-gon | hanging-node hex | 24 | 3 prism, 6 pyramid, 2 tet | 0 | 2.8e-15 | 44.9 |
| 8 faces: 6 quad + 2 5-gon | hanging-node hex | 22 | 6 pyramid, 6 tet | 1 | 6.3e-14 | 24.0 |
| 18 faces: 16 quad + 2 8-gon | hanging-node hex | 19 | 2 hex, 8 prism | 0 | 1.0e-15 | 53.2 |
| 6 faces: 1 tri + 3 quad + 1 5-gon + 1 6-gon | polyhedron | 14 | 3 pyramid, 8 tet | 1 | 3.4e-14 | 30.0 |
| 5 faces: 1 tri + 3 quad + 1 5-gon | polyhedron | 14 | 3 pyramid, 4 tet | 1 | 1.5e-13 | 20.3 |
| 9 faces: 4 quad + 4 5-gon + 1 6-gon | hanging-node hex | 14 | 2 prism, 4 pyramid, 2 tet | 0 | 1.3e-14 | 53.7 |
| 6 faces: 1 tri + 2 quad + 2 5-gon + 1 7-gon | polyhedron | 12 | 2 pyramid, 12 tet | 1 | 3.2e-14 | 30.4 |
| 9 faces: 4 quad + 3 5-gon + 1 6-gon + 1 7-gon | hanging-node hex | 11 | 1 prism, 4 pyramid, 6 tet | 0 | 7.8e-15 | 41.7 |
| 8 faces: 8 quad | polyhedron | 11 | 8 pyramid | 1 | 6.7e-14 | 44.9 |
| 4 faces: 4 quad | polyhedron | 11 | 4 pyramid | 1 | 5.4e-13 | 25.9 |
| 8 faces: 1 tri + 4 quad + 3 5-gon | polyhedron | 10 | 4 pyramid, 10 tet | 1 | 3.4e-14 | 43.7 |
| 4 faces: 1 tri + 2 quad + 1 5-gon | polyhedron | 10 | 2 pyramid, 4 tet | 1 | 8.4e-14 | 11.9 |
| 10 faces: 6 quad + 2 5-gon + 2 6-gon | hanging-node hex | 10 | 6 pyramid, 14 tet | 1 | 4.0e-15 | 26.3 |
| 6 faces: 3 quad + 3 6-gon | hanging-node hex | 9 | 3 pyramid, 12 tet | 1 | 2.0e-15 | 45.8 |
| 6 faces: 2 quad + 3 5-gon + 1 7-gon | hanging-node hex | 9 | 2 prism, 1 pyramid, 2 tet | 0 | 5.0e-15 | 42.5 |
| 11 faces: 7 quad + 2 5-gon + 2 6-gon | hanging-node hex | 9 | 7 pyramid, 14 tet | 1 | 1.6e-15 | 31.6 |
| 10 faces: 8 quad + 2 5-gon | polyhedron | 9 | 8 pyramid, 6 tet | 1 | 4.0e-15 | 38.7 |
| 7 faces: 4 quad + 2 5-gon + 1 6-gon | hanging-node hex | 8 | 1 prism, 3 pyramid, 2 tet | 1 | 3.2e-14 | 32.5 |
| 8 faces: 5 quad + 1 5-gon + 1 6-gon + 1 7-gon | hanging-node hex | 7 | 5 pyramid, 12 tet | 1 | 5.3e-14 | 44.4 |
| 9 faces: 5 quad + 1 5-gon + 2 6-gon + 1 7-gon | hanging-node hex | 7 | 1 prism, 5 pyramid, 4 tet | 0 | 1.1e-14 | 52.3 |
| 21 faces: 20 quad + 1 8-gon | hanging-node hex | 6 | 21 pyramid, 4 tet | 1 | 6.7e-16 | 76.4 |
| 6 faces: 1 quad + 4 5-gon + 1 6-gon | hanging-node hex | 6 | 1 pyramid, 9 tet | 0 | 2.1e-15 | 42.3 |
| 5 faces: 4 quad + 1 6-gon | polyhedron | 6 | 4 pyramid, 4 tet | 1 | 4.2e-14 | 27.0 |
| 12 faces: 8 quad + 2 5-gon + 2 7-gon | hanging-node hex | 6 | 9 pyramid, 14 tet | 1 | 2.8e-15 | 30.5 |
| 7 faces: 2 tri + 2 quad + 2 5-gon + 1 6-gon | polyhedron | 6 | 2 pyramid, 12 tet | 1 | 7.3e-15 | 42.0 |
| 4 faces: 2 tri + 2 quad | polyhedron | 6 | 2 pyramid, 2 tet | 1 | 9.5e-14 | 29.6 |
| 10 faces: 1 tri + 5 quad + 2 5-gon + 1 6-gon + 1 7-gon | hanging-node hex | 6 | 5 pyramid, 16 tet | 1 | 2.7e-14 | 44.6 |
| 6 faces: 2 quad + 4 5-gon | hanging-node hex | 6 | 2 pyramid, 6 tet | 0 | 6.4e-15 | 52.2 |
| 6 faces: 2 quad + 1 5-gon + 2 6-gon + 1 7-gon | hanging-node hex | 5 | 3 pyramid, 14 tet | 1 | 4.9e-15 | 55.5 |
| 6 faces: 1 quad + 3 5-gon + 1 6-gon + 1 7-gon | hanging-node hex | 5 | 4 pyramid, 4 tet | 0 | 3.6e-15 | 64.3 |
| 7 faces: 3 quad + 4 5-gon | hanging-node hex | 5 | 1 prism, 2 pyramid, 4 tet | 1 | 7.2e-15 | 30.7 |
| 6 faces: 2 quad + 2 5-gon + 2 6-gon | hanging-node hex | 5 | 2 pyramid, 7 tet | 0 | 9.4e-15 | 61.7 |
| 6 faces: 2 quad + 2 6-gon + 2 7-gon | hanging-node hex | 5 | 3 pyramid, 16 tet | 1 | 1.9e-14 | 69.8 |
| 9 faces: 5 quad + 4 6-gon | hanging-node hex | 4 | 5 pyramid, 8 tet | 0 | 1.3e-15 | 63.2 |
| 10 faces: 6 quad + 2 5-gon + 2 7-gon | polyhedron | 3 | 6 pyramid, 16 tet | 1 | 2.5e-15 | 23.2 |
| 10 faces: 6 quad + 4 5-gon | hanging-node hex | 3 | 6 pyramid, 12 tet | 1 | 3.0e-15 | 42.4 |
| 8 faces: 4 quad + 2 5-gon + 2 6-gon | hanging-node hex | 3 | 4 pyramid, 14 tet | 1 | 2.0e-15 | 21.6 |
| 4 faces: 2 quad + 2 5-gon | polyhedron | 2 | 2 pyramid, 4 tet | 1 | 7.0e-14 | 44.8 |
| 9 faces: 5 quad + 2 5-gon + 2 7-gon | polyhedron | 2 | 5 pyramid, 16 tet | 1 | 1.7e-15 | 20.6 |
| 9 faces: 1 tri + 4 quad + 2 5-gon + 1 6-gon + 1 7-gon | polyhedron | 2 | 4 pyramid, 16 tet | 1 | 1.1e-14 | 48.0 |
| 14 faces: 10 quad + 2 5-gon + 2 6-gon | hanging-node hex | 2 | 10 pyramid, 14 tet | 1 | 3.9e-14 | 55.1 |
| 12 faces: 10 quad + 2 7-gon | polyhedron | 2 | 10 pyramid, 10 tet | 1 | 1.6e-15 | 42.0 |
| 13 faces: 9 quad + 2 5-gon + 2 7-gon | polyhedron | 2 | 9 pyramid, 16 tet | 1 | 1.3e-15 | 37.1 |
| 10 faces: 5 quad + 2 5-gon + 3 6-gon | polyhedron | 2 | 5 pyramid, 18 tet | 1 | 1.7e-15 | 36.4 |
| 10 faces: 8 quad + 2 8-gon | polygonal prism | 2 | 6 prism | 0 | 8.2e-16 | 63.3 |
| 11 faces: 6 quad + 4 5-gon + 1 6-gon | hanging-node hex | 1 | 6 pyramid, 16 tet | 1 | 8.1e-15 | 47.0 |
| 5 faces: 3 quad + 1 5-gon + 1 7-gon | polyhedron | 1 | 3 pyramid, 8 tet | 1 | 3.8e-16 | 37.7 |
| 15 faces: 12 quad + 2 7-gon + 1 8-gon | hanging-node hex | 1 | 4 prism, 11 pyramid, 6 tet | 1 | 8.1e-16 | 68.5 |
| 8 faces: 4 quad + 2 5-gon + 1 6-gon + 1 8-gon | hanging-node hex | 1 | 2 prism, 3 pyramid, 3 tet | 0 | 1.6e-15 | 58.1 |
| 10 faces: 8 quad + 2 7-gon | polyhedron | 1 | 8 pyramid, 10 tet | 1 | 3.1e-15 | 50.1 |
| 15 faces: 11 quad + 2 5-gon + 2 8-gon | polyhedron | 1 | 12 pyramid, 16 tet | 1 | 6.4e-16 | 33.7 |
| 10 faces: 8 quad + 2 6-gon | polyhedron | 1 | 8 pyramid, 8 tet | 1 | 4.1e-16 | 52.1 |
