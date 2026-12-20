# Sea reflection in Sionna RT

This fork of [NVIDIA Sionna RT 2.0.1](https://github.com/NVlabs/sionna-rt/tree/v2.0.1) models a radio signal reflecting once from a regular wave. It changes two parts of the solver. The **mirror test** locates a reflection on the wave. The optional **curved-mirror factor** accounts for the focusing or spreading of the reflected field.

The changes are on `sea-mirror-reflection`. They take effect only for a registered strip mesh. With no registration, the original solver runs. For buoy and ship scenes, controls and experiments, see [Maritime Radio Simulation](https://github.com/zhouyou-gu/maritime-radio-sim).

## Why the two changes belong together

At a grazing angle, a small change in surface slope can shift a reflection across several facets. A test against each flat facet can miss a reflection that exists on the smooth wave. Finding the point solves only the geometry. A curved surface also redirects neighbouring rays, changing the strength and phase of the signal at the receiver.

| Solver stage | Change on the registered mesh |
| --- | --- |
| [Image method](src/sionna/rt/path_solvers/image_method.py) | Average the normals of adjacent facets at each edge. Interpolate the slope across the strip. Test for a sign change in the reflection condition and bisect the interval to locate the mirror point. |
| [Field calculation](src/sionna/rt/path_solvers/field_calculator.py) | With `curved_mirror_factor=True`, multiply the reflected field by the geometric-optics divergence factor and apply a 90° phase shift beyond a focus. |

## Install and use this branch

```bash
python -m pip install "sionna-rt @ git+https://github.com/zhouyou-gu/sionna-rt-maritime.git@sea-mirror-reflection"
```

Register a mesh from a loaded scene immediately before calling the path solver. In this example, `scene`, `solver` and `flags` are the usual Sionna inputs. `corner_x` and `corner_z` are the coordinates in metres used to build the sea.

```python
from sionna.rt.path_solvers import image_method

image_method.set_neighbour_normals(
    scene.objects["sea"].mi_mesh,
    corner_x[0],
    corner_x[1] - corner_x[0],
    corner_z,
    curved_mirror_factor=True,
)
try:
    paths = solver(scene, **flags)
finally:
    image_method.clear_neighbour_normals()
```

Registration is global to the Python module. Use one registered mesh at a time. To isolate the mirror test, set `curved_mirror_factor=False`. For a complete example, see [the comparison script](https://github.com/zhouyou-gu/maritime-radio-sim/blob/main/scripts/realistic_wave_check.py) and [mesh construction](https://github.com/zhouyou-gu/maritime-radio-sim/blob/main/maritime/scene.py).

## Scope and limits

- The surface height varies along x and is uniform along y. Supply N + 1 equally spaced x positions and their heights for N strips. The two triangles of strip i must have primitive indices i and i + N, counting from zero.
- Only single specular reflections on this mesh change. The ray launch still determines the candidate facets. A missed candidate cannot be recovered by the mirror test.
- Represent a flat stretch with one facet. The candidate search keeps one candidate per plane. Several coplanar facets can therefore lose a reflection.
- The default blocking tolerance is 0.25 m along a ray, to allow for intersection rounding at grazing angles. The curvature factor grows without bound near a focus. Compare with a wave calculation before interpreting large peaks.
- The companion experiments cover regular waves. A directional sea varies across the link and falls outside this mesh model.

The original Sionna RT README follows. Its PyPI installation instructions install the upstream package. Use the Git command above for this fork. See the [Apache 2.0 licence](LICENSE-2.0.txt).

---

<!--
SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->
# Sionna RT: The Ray Tracing Package of Sionna&trade;

[Sionna RT](https://nvlabs.github.io/sionna-rt) is the stand-alone ray tracing package of the [Sionna&trade; Library for Research
on Communication Systems](https://github.com/NVlabs/sionna).
It is built on top of [Mitsuba 3](https://github.com/mitsuba-renderer/mitsuba3) and is interoperable with
[TensorFlow](https://www.tensorflow.org/), [PyTorch](https://pytorch.org/), and [JAX](https://jax.readthedocs.io/en/latest/index.html).

The official documentation can be found on the [Sionna
website](https://nvlabs.github.io/sionna/).


## Installation

The recommended way to install Sionna RT is via pip:

```
pip install sionna-rt
```

Sionna RT has the same requirements as Mitsuba 3 and we refer to its
[installation guide](https://mitsuba.readthedocs.io/en/stable/) for further information.

To run Sionna RT on CPU, [LLVM](https://llvm.org) is required by Dr.Jit.
Please check the [installation instructions for the LLVM backend](https://drjit.readthedocs.io/en/latest/what.html#backends).

### Installation from source
After to cloning the repository, you can install
``sionna-rt`` by running the following command from within the repository's root directory:

```
pip install .
```


## Testing
First, you need to install the test requirements by executing the
following command from the repository's root directory:

```
pip install '.[test]'
```

The unit tests can then be executed by running ``pytest`` from within the
``test`` folder.

## Building the Documentation
Install the requirements for building the documentation by running the following
command from the repository's root directory:

```
pip install '.[doc]'
```

You might need to install [pandoc](https://pandoc.org) manually.

You can then build the documentation by executing ``make html`` from within the ``doc`` folder.

The documentation can then be served by any web server, e.g.,

```
python -m http.server --dir build/html
```

## For Developers

The documentation of Sionna RT includes [developer guides](https://nvlabs.github.io/sionna/rt/developer/developer.html)
explaining how to extend it with custom antenna patterns, radio materials, etc.

Development requirements can be installed by executing from the repository's root directory:

```
pip install '.[dev]'
```

Linting of the code can be achieved by running ```pylint src/``` from the
repository's root directory.

## License and Citation

Sionna RT is Apache-2.0 licensed, as found in the [LICENSE](https://github.com/nvlabs/sionna-rt/blob/main/LICENSE) file.

If you use this software, please cite it as:
```bibtex
@software{sionna,
 title = {Sionna},
 author = {Hoydis, Jakob and Cammerer, Sebastian and {Ait Aoudia}, Fayçal and Nimier-David, Merlin and Maggi, Lorenzo and Marcus, Guillermo and Vem, Avinash and Keller, Alexander},
 note = {https://nvlabs.github.io/sionna/},
 year = {2022},
 version = {2.0.1}
}
```
