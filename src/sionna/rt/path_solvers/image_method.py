#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Implementation of the image method"""

import drjit as dr
import mitsuba as mi
import numpy as np
from typing import Tuple

from sionna.rt.utils import spawn_ray_to, offset_p, first_order_diffraction_point,\
    vector_plane_reflection, point_plane_reflection
from sionna.rt.constants import InteractionType, MIN_SEGMENT_LENGTH, EPSILON_FLOAT
from sionna.rt.utils.ray_tracing import spawn_ray_towards
from .paths_buffer import PathsBuffer, PathsBufferBase


# ---------------------------------------------------------------------------
# Changes against stock Sionna RT 2.0.1, for a single mirror reflection off a
# registered strip mesh (a surface uniform along y, with facet corners evenly
# spaced along x). Without a registered mesh Sionna is the stock one.
#
# 1. Mirror test with a threshold from the normals of the neighbouring facets
#    (this file). The normal at each edge of a facet is the mean of the
#    normals of the two facets that meet there, and the normal changes evenly
#    across the facet from one edge normal to the other. A facet hit by a ray
#    is kept if the normal that mirrors the source to the target is reached
#    between its two edges, and the mirror point is the point of the facet
#    with that normal. The stock test keeps a facet only if the mirror point
#    of its own flat plane lies on it.
#
# 2. Curved-mirror factor (field_calculator.py, optional). The coefficient of
#    the reflection is multiplied by the factor of geometric optics for a
#    curved mirror. Stock Sionna gives every mirror reflection the strength of
#    a flat mirror.
#
# Limits, none of them handled by a fallback:
# - Only single mirror reflections off the registered mesh are changed.
# - Stock Sionna records one candidate for all facets of one plane. A flat
#   part of the registered mesh must therefore be one facet; on several
#   coplanar facets a mirror point is lost unless it lies on the recorded one.
# - The curved-mirror factor has no upper limit: it grows without bound where
#   the mirror point approaches a focus.
# ---------------------------------------------------------------------------

class NeighbourNormals:
    r"""
    Strip mesh whose single mirror reflections use the mirror test with a
    threshold from the normals of the neighbouring facets

    :param mi_mesh: Mitsuba mesh of the strip surface, built with the
        triangles of strip :math:`i` at the primitive indices :math:`i` and
        :math:`i + N`, for :math:`N` strips
    :param corner_x0: x coordinate of the first facet corner [m]
    :param corner_dx: Spacing of the facet corners along x [m]
    :param corner_z: Heights of the facet corners [m]
    :param curved_mirror_factor: If `True`, the field calculator multiplies
        the coefficient of every single mirror reflection off this mesh by
        the curved-mirror factor of :meth:`curve_factor`
    :param blocking_tolerance: A ray counts as blocked if it meets the scene
        more than this length before the mirror point [m]. The length covers
        the rounding of single-precision ray intersections at low angles.
    """

    def __init__(self, mi_mesh, corner_x0, corner_dx, corner_z,
                 curved_mirror_factor=False, blocking_tolerance=0.25):
        z = np.asarray(corner_z, dtype=np.float64)
        self.shape = dr.reinterpret_array(mi.UInt, mi.ShapePtr(mi_mesh))[0]
        self.x0 = float(corner_x0)
        self.dx = float(corner_dx)
        self.strips = len(z) - 1
        self.curved_mirror_factor = bool(curved_mirror_factor)
        self.blocking_tolerance = float(blocking_tolerance)
        # At every corner, the slope of the mean of the normals of the two
        # facets that meet there; at the two ends, the slope of the one facet
        angle = np.arctan(np.diff(z)/self.dx)
        corner_angle = np.concatenate([angle[:1], 0.5*(angle[:-1] + angle[1:]),
                                       angle[-1:]])
        self.z = mi.Float64(z)
        self.corner_slope = mi.Float64(np.tan(corner_angle))
        dr.eval(self.z, self.corner_slope)

    def mirror_point(self, primitive, source, target, active):
        r"""
        Tests the facet of ``primitive`` for a mirror point from ``source`` to
        ``target``

        :return: Flag set if the facet holds a mirror point, unit normal of
            the mirror plane, and mirror point
        """
        strip = primitive % mi.UInt(self.strips)
        z_l = dr.gather(mi.Float64, self.z, strip, active)
        z_r = dr.gather(mi.Float64, self.z, strip + 1, active)
        m_l = dr.gather(mi.Float64, self.corner_slope, strip, active)
        m_r = dr.gather(mi.Float64, self.corner_slope, strip + 1, active)
        x_l = self.x0 + mi.Float64(strip)*self.dx
        sx, sy, sz = mi.Float64(source.x), mi.Float64(source.y), mi.Float64(source.z)
        tx, ty, tz = mi.Float64(target.x), mi.Float64(target.y), mi.Float64(target.z)

        def difference(u):
            # Zero where the normal of the surface, with the slope changing
            # evenly from one edge to the other, mirrors source to target.
            # The surface is uniform along y, so the test is made in the x-z
            # plane.
            x = x_l + u*self.dx
            z = z_l + u*(z_r - z_l)
            m = m_l + u*(m_r - m_l)
            l1 = dr.sqrt(dr.square(sx - x) + dr.square(sz - z))
            l2 = dr.sqrt(dr.square(tx - x) + dr.square(tz - z))
            bx = (sx - x)*dr.rcp(l1) + (tx - x)*dr.rcp(l2)
            bz = (sz - z)*dr.rcp(l1) + (tz - z)*dr.rcp(l2)
            return bx + m*bz, x, z, m, l1, l2

        # The facet holds a mirror point if the difference changes sign
        # between its two edges. The point is located by halving the
        # interval 60 times, i.e., to the precision of double numbers for a
        # facet of any length. (For a facet without a sign change the result
        # below is not used.)
        fa = difference(0.)[0]
        fb = difference(1.)[0]
        found = (fa > 0.) ^ (fb > 0.)
        a = fa*0.
        b = a + 1.
        for _ in range(60):
            u = 0.5*(a + b)
            left = (difference(u)[0] > 0.) == (fa > 0.)
            a = dr.select(left, u, a)
            b = dr.select(left, b, u)
        u = 0.5*(a + b)

        _, x, z, m, l1, l2 = difference(u)
        y = sy + (ty - sy)*l1*dr.rcp(l1 + l2)
        point = mi.Point3f(mi.Float(x), mi.Float(y), mi.Float(z))
        # Mirror plane: through the mirror point, with the normal that
        # bisects the directions to source and target
        normal = dr.normalize(dr.normalize(source - point)
                              + dr.normalize(target - point))
        # Source and target must lie on the upper side of the surface
        upper = dr.normalize(mi.Vector3f(mi.Float(-m), 0., 1.))
        found &= dr.dot(normal, upper) > 0.
        return found, normal, point

    def curve_factor(self, primitive, point, source, target, active):
        r"""
        Curved-mirror factor of geometric optics for a mirror reflection at
        ``point`` on the facet of ``primitive``

        A mirror point on a curved surface spreads or focuses the reflected
        wave, against a flat mirror. With the path length :math:`\ell` along
        the surface, in the vertical plane across the strips, the factor on
        the field is :math:`\sqrt{\ell''_\text{flat} / |\ell''|}`, where
        :math:`\ell''_\text{flat} = \sin^2\psi (1/\ell_1 + 1/\ell_2)`
        is the second derivative for the flat tangent plane and
        :math:`\ell'' = \ell''_\text{flat} - 2 \kappa \sin\psi` the one
        for the surface, with :math:`\psi` the grazing angle,
        :math:`\ell_1, \ell_2` the lengths of the two legs in that plane,
        and :math:`\kappa` the curvature (positive in a hollow). The
        curvature is the change of the slope across the facet, from the same
        edge normals as the mirror test. Where :math:`\ell'' < 0` (the path
        length is largest at the mirror point) the wave has passed a focus
        and its phase turns by 90 degrees. The factor has no upper limit: it
        grows without bound where :math:`\ell''` approaches zero.

        :return: Factor on the magnitude of the field, and flag set where the
            phase turns by 90 degrees
        """
        strip = primitive % mi.UInt(self.strips)
        m_l = dr.gather(mi.Float64, self.corner_slope, strip, active)
        m_r = dr.gather(mi.Float64, self.corner_slope, strip + 1, active)
        x_l = self.x0 + mi.Float64(strip)*self.dx
        px, pz = mi.Float64(point.x), mi.Float64(point.z)
        m = m_l + (px - x_l)/self.dx*(m_r - m_l)
        norm = dr.sqrt(1. + m*m)
        curvature = (m_r - m_l)/self.dx*dr.rcp(norm*norm*norm)
        sx, sz = mi.Float64(source.x) - px, mi.Float64(source.z) - pz
        tx, tz = mi.Float64(target.x) - px, mi.Float64(target.z) - pz
        l1 = dr.sqrt(sx*sx + sz*sz)
        l2 = dr.sqrt(tx*tx + tz*tz)
        sine = 0.5*((sz - m*sx)*dr.rcp(l1) + (tz - m*tx)*dr.rcp(l2))*dr.rcp(norm)
        flat = sine*sine*(dr.rcp(l1) + dr.rcp(l2))
        bend = flat - 2.*curvature*sine
        factor = dr.sqrt(flat*dr.rcp(dr.abs(bend)))
        return mi.Float(factor), bend < 0.


# Registered strip mesh, or None for stock Sionna
neighbour_normals = None

def set_neighbour_normals(mi_mesh, corner_x0, corner_dx, corner_z,
                          curved_mirror_factor=False, blocking_tolerance=0.25):
    r"""
    Registers the strip mesh whose single mirror reflections use the mirror
    test with a threshold from the normals of the neighbouring facets. See
    :class:`NeighbourNormals` for the parameters.
    """
    global neighbour_normals
    neighbour_normals = NeighbourNormals(mi_mesh, corner_x0, corner_dx, corner_z,
                                         curved_mirror_factor,
                                         blocking_tolerance)

def clear_neighbour_normals():
    r"""Restores stock Sionna"""
    global neighbour_normals
    neighbour_normals = None


class ImageMethod:
    r"""
    Image method for evaluating specular chains and specular suffixes candidates

    A specular chain (suffix) is a path (suffix) that consists only of specular
    reflections and refractions.

    This class processes the candidate specular suffixes and specular chains
    using the image method to compute valid paths from the candidates specular
    chains and suffixes. It consists in 5 steps:

    1. The depth at which the specular suffix starts is determined.
    This depth corresponds to the lowest depth from which the path consists only
    of specular reflections and refraction. For specular chains, this depth
    equals to one.

    2. The source of the specular suffix is determined. For specular chains, it
    is simply the source of the path. For specular suffixes, it is
    the intersection point preceding the specular suffix.

    4. Image computations: Images of the sources are computed by reflecting them
    on surfaces on which a specular reflection occurred. Refraction events
    are ignored during this step.

    5. Backtracking: Tracing is done backward from the targets to the sources,
    by spawning rays toward the images, first from the target, then from the
    intersection points of the rays with the scene. These intersection
    points are the final vertices of the paths for specular reflections and
    refractions. If intersections with other primitives than the ones computed
    during the candidates generation are found, then the paths are discarded,
    i.e., flagged as a non-valid candidate.
    """

    def __init__(self):

        # Dr.Jit mode for running the loops that implement the image method
        # Symbolic mode is the fastest mode but does not currently support
        # backpropagation of gradients
        self._loop_mode = "symbolic"


    @property
    def loop_mode(self):
        r"""Get/set the Dr.Jit mode used to evaluate the loops that implement
        the solver. Should be one of "evaluated" or "symbolic". Symbolic mode
        (default) is the fastest one but does not support automatic
        differentiation.

        :type: "evaluated" | "symbolic"
        """
        return self._loop_mode

    @loop_mode.setter
    def loop_mode(self, mode):
        if mode not in ("evaluated", "symbolic"):
            raise ValueError("Invalid loop mode. Must be either 'evaluated'"
                             " or 'symbolic'")
        self._loop_mode = mode

    def __call__(self,
                 scene: mi.Scene,
                 paths: PathsBuffer,
                 diffraction: bool,
                 diffraction_lit_region: bool,
                 src_positions: mi.Point3f,
                 tgt_positions: mi.Point3f) -> PathsBuffer:
        r"""
        Exectues the image method

        :param scene: Mitsuba scene
        :param paths: Candidate paths
        :param diffraction: Flag indicating if diffraction is enabled
        :param diffraction_lit_region: Flag indicating if diffraction in the
        lit region is enabled
        :param src_positions: Positions of the sources
        :param tgt_positions: Positions of the targets

        :return: Processed paths
        """

        # Stop immediately if there are no paths
        if paths.buffer_size == 0:
            return paths

        # Candidates are the paths not marked as valid during the candidates
        # generation process
        valid_candidate = ~paths.valid

        # Gather the source and target of every path
        paths_sources, paths_targets\
            = self._gather_paths_sources_targets(paths, src_positions,
                                                 tgt_positions, valid_candidate)

        # Depth at which the specular suffixes start
        sf_start_depth = self._specular_chain_start_depth(paths,
                                                          valid_candidate)

        # Position of the specular suffixes sources
        sf_source = self._get_sf_source(paths, paths_sources, sf_start_depth,
                                        valid_candidate)

        ## Image method ##

        # Computes the images of the sources
        source_images, o_prime, zeta_prime, mirror = \
            self._compute_images(paths, diffraction, sf_source, sf_start_depth,
                                 valid_candidate, paths_targets)

        if diffraction:
            # Computes the images of the edges
            diffraction_point = first_order_diffraction_point(source_images,
                                                            paths_targets,
                                                            o_prime,
                                                            zeta_prime)

            # Compute diffraction point images
            valid_candidate = self._compute_diffraction_point_images(
                diffraction_point, valid_candidate, paths)

        # Backtrack
        valid_candidate = self._backtrack(scene, paths, diffraction,
                                          diffraction_lit_region,
                                          paths_targets,
                                          sf_source, sf_start_depth,
                                          valid_candidate, mirror)

        ## ## ## ## ## ##

        # Update the candidate valid status
        paths.valid |= valid_candidate
        dr.schedule(paths.valid)

        return paths

    ##################################################
    # Internal methods
    ##################################################

    def _gather_paths_sources_targets(self,
                                      paths,
                                      src_positions: mi.Point3f,
                                      tgt_positions: mi.Point3f,
                                      valid_candidate: mi.Bool
                                      ) -> Tuple[mi.Point3f, mi.Point3f]:
        r"""
        Gathers the sources and targets of every paths

        :param paths: Candidate paths
        :param src_positions: Positions of the sources
        :param tgt_positions  Positions of the targets
        :param valid_candidate: Flags specifying candidates marked as valid

        :return: Sources and targets of all paths
        """

        paths_sources = dr.gather(mi.Point3f, src_positions,
                                  paths.source_indices, valid_candidate)
        paths_targets = dr.gather(mi.Point3f, tgt_positions,
                                  paths.target_indices, valid_candidate)
        return paths_sources, paths_targets

    @dr.syntax
    def _specular_chain_start_depth(self,
                                    paths: PathsBuffer,
                                    valid_candidate: mi.Bool) -> mi.UInt:
        r"""
        Determines the depth at which the specular suffixes start

        :param paths: Candidate paths
        :param valid_candidate: Flags specifying candidates marked as valid

        :return: Depths at which the specular suffixes start
        """

        max_depth = paths.max_depth
        max_num_paths = paths.buffer_size

        # Array for storing the depth at which the specular suffix starts
        sf_start_depth = dr.full(mi.UInt, max_depth, max_num_paths)

        active = dr.copy(valid_candidate)
        depth = mi.UInt(max_depth)
        while dr.hint(active, mode=self.loop_mode):

            int_type = paths.get_interaction_type(depth, active)
            specular = int_type == InteractionType.SPECULAR
            refraction = int_type == InteractionType.REFRACTION
            diffraction = int_type == InteractionType.DIFFRACTION
            none = int_type == InteractionType.NONE

            # If not in the specular suffix anymore, then deactivate the path to
            # stop updating the corresponding entry in `sf_start_depth`
            active &= (specular | refraction | diffraction | none)

            # Update the starting point if the ray is active
            sf_start_depth = dr.select(active, depth, sf_start_depth)

            depth -= 1
            active &= depth > 0

        return sf_start_depth

    def _get_sf_source(self,
                       paths: PathsBuffer,
                       paths_sources: mi.Point3f,
                       sf_start_depth: mi.UInt,
                       valid_candidate: mi.Bool) -> mi.Point3f:
        r"""
        Returns the sources positions of the specular suffixes, which is
        * The source of the path if the path is a specular chain
        * The vertex of the last diffuse reflection if the path is not a
            specular chain but ends with a specular suffix

        :param paths: Candidate paths
        :param paths_sources: Sources of every paths
        :param sf_start_depth: Depths at which the specular suffixes start
        :param valid_candidate: Flags specifying candidates marked as valid

        :return: Positions of the sources of the specular suffixes
        """

        sf_source = sf_start_depth == 1

        last_diff_depth = sf_start_depth - 1
        last_diff_depth = dr.select(sf_source, 1, last_diff_depth)

        vertex = paths.get_vertex(last_diff_depth, valid_candidate)
        sf_source = dr.select(sf_source, paths_sources, vertex)

        return sf_source

    @dr.syntax
    def _compute_images(self,
                        paths: PathsBuffer,
                        diffraction_enabled: bool,
                        sf_source: mi.Point3f,
                        sf_start_depth: mi.UInt,
                        valid_candidate: mi.Bool,
                        paths_targets: mi.Point3f):
        r"""
        Computes the images of the sources

        This is the first step of the image method.
        The images coordinates are stored in ``path.vertices``.

        :param paths: Candidate paths
        :param diffraction_enabled: Flag indicating if diffraction is enabled
        :param sf_source: Positions of the sources of the specular suffixes
        :param sf_start_depth: Depths at which the specular suffixes starts
        :param valid_candidate: Flag specifying candidates marked as valid

        :return: Images of the sources
        """

        max_depth = paths.max_depth
        num_paths = paths.buffer_size

        # Images of the source
        source_images = dr.copy(sf_source)

        # Diffracting wedges
        wedges = None
        o_prime = None
        zeta_prime = None
        if diffraction_enabled:
            wedges = paths.diffracting_wedges
            # Images of the edges
            o_prime = dr.zeros(mi.Point3f, num_paths)
            zeta_prime = dr.zeros(mi.Vector3f, num_paths)

        normal = dr.zeros(mi.Vector3f, num_paths)
        active = dr.copy(valid_candidate)
        depth = dr.full(mi.UInt, 1, num_paths)
        # Temporary copy to avoid write-after-read in the symbolic loop.
        paths_base = PathsBufferBase.from_paths_buffer(paths)

        # Change against stock: data of the candidates that use the mirror
        # test with a threshold from the neighbouring facets' normals, i.e.,
        # single mirror reflections off the registered mesh
        mesh = neighbour_normals
        use_mesh = mesh is not None
        on_mesh_any = dr.full(mi.Bool, False, num_paths)
        mirror_found = dr.full(mi.Bool, False, num_paths)
        mirror_point = dr.zeros(mi.Point3f, num_paths)
        single_bounce = dr.full(mi.Bool, True, num_paths)
        if use_mesh and max_depth > 1:
            single_bounce = paths.get_interaction_type(
                dr.full(mi.UInt, 2, num_paths), valid_candidate)\
                    == InteractionType.NONE

        while dr.hint(active, mode=self.loop_mode):

            int_type = paths.get_interaction_type(depth, active)
            specular = (int_type == InteractionType.SPECULAR) & active
            diffraction = (int_type == InteractionType.DIFFRACTION) & active
            none = (int_type == InteractionType.NONE) & active
            # Deactivate the ray if no interaction
            active &= ~none

            # Flag indicating if this specular interaction is part of the
            # specular suffix
            in_sf = depth >= sf_start_depth
            specular &= in_sf

            # Store the edge properties
            if diffraction_enabled:
                o_prime[diffraction] = wedges.o
                zeta_prime[diffraction] = wedges.e_hat

            # Read the normal to the reflecting plate and the vertex lying on
            # the reflecting plate
            vertex = paths_base.get_vertex(depth, specular)
            normal = paths.get_primitive_props(depth,
                                               return_normal=True,
                                               return_vertices=False,
                                               active=specular)

            # Change against stock: for a single mirror reflection off the
            # registered mesh, the mirror plane passes through the mirror
            # point found on the facet, with the normal that mirrors the
            # source to the target there
            plate_point = vertex
            if use_mesh:
                on_mesh = specular & (depth == 1) & (sf_start_depth == 1)\
                    & single_bounce\
                    & (paths.get_shape(depth, specular) == mesh.shape)
                found, found_normal, found_point = mesh.mirror_point(
                    paths.get_primitive(depth, on_mesh), source_images,
                    paths_targets, on_mesh)
                normal = dr.select(on_mesh & found, found_normal,
                                   mi.Vector3f(normal))
                plate_point = dr.select(on_mesh & found, found_point, vertex)
                on_mesh_any |= on_mesh
                mirror_found = dr.select(on_mesh, found, mirror_found)
                mirror_point = dr.select(on_mesh, found_point, mirror_point)

            # Compute the image of the current vertex with respect to the
            # reflecting plate
            source_images = point_plane_reflection(source_images,
                                                   normal,
                                                   plate_point,
                                                   specular)

            # Use path vertices as a buffer to store the source images
            paths.set_vertex(depth, source_images, in_sf)

            # Compute the image of the edge
            if diffraction_enabled:
                o_prime = point_plane_reflection(o_prime, normal, vertex,
                                                 specular)
                zeta_prime = vector_plane_reflection(zeta_prime, normal,
                                                     specular)

            depth += 1
            active &= depth <= max_depth

        mirror = (mesh, on_mesh_any, mirror_found, mirror_point)\
            if use_mesh else None
        return source_images, o_prime, zeta_prime, mirror

    @dr.syntax
    def _compute_diffraction_point_images(self,
                                          diffraction_point: mi.Float,
                                          valid_candidate: mi.Bool,
                                          paths: PathsBuffer) -> mi.Bool:
        r"""
        Compute the images of the diffraction point with respect to the
        reflecting plates encountered along the path

        :param diffraction_point: Position of the diffraction point on the edge
        :param valid_candidate: Mask indicating which paths are valid candidates
        :param paths: Buffer containing the paths

        :return: Mask indicating which paths are valid candidates
        """

        max_depth = paths.max_depth
        num_paths = paths.buffer_size

        # Images of the edges
        o_prime = dr.zeros(mi.Point3f, num_paths)
        zeta_prime = dr.zeros(mi.Vector3f, num_paths)

        # Diffracting wedges
        wedges = paths.diffracting_wedges

        # Check if the diffraction point lies on the edge
        valid_diffraction = (diffraction_point > 0) &\
                            (diffraction_point < wedges.length)

        # If diffraction occurs, then all subsequent interactions source images
        # are replaced by the diffraction point image.
        # The diffraction point image is used later during backtracking to
        # compute the path vertices.
        diffraction_occurred = dr.full(mi.Bool, False, num_paths)

        normal = dr.zeros(mi.Vector3f, num_paths)
        active = dr.copy(valid_candidate)
        depth = dr.full(mi.UInt, 1, num_paths)
        while dr.hint(active, mode=self.loop_mode):

            int_type = paths.get_interaction_type(depth, active)
            specular = (int_type == InteractionType.SPECULAR) & active
            diffraction = (int_type == InteractionType.DIFFRACTION) & active
            none = (int_type == InteractionType.NONE) & active
            # Deactivate the ray if no interaction
            active &= ~none

            diffraction_occurred |= diffraction

            # Deactivate ray if diffraction point does not lie on the edge
            active &= valid_diffraction | ~diffraction
            diffraction_occurred &= valid_diffraction | ~diffraction

            # Mark candidate as invalid if diffraction point is not on the edge
            valid_candidate &= valid_diffraction | ~diffraction

            # Store the edge properties
            o_prime[diffraction & valid_diffraction] = wedges.o
            zeta_prime[diffraction & valid_diffraction] = wedges.e_hat

            # Read the normal to the reflecting plate and the vertex lying on
            # the reflecting plate
            normal, vertex, _, _ =\
                paths.get_primitive_props(depth,
                                          return_normal=True,
                                          return_vertices=True,
                                          active=specular)

            # Compute the image of the edge
            o_prime = point_plane_reflection(o_prime, normal, vertex, specular)
            zeta_prime = vector_plane_reflection(zeta_prime, normal, specular)

            # Diffraction point in the image space at this depth
            p = o_prime + diffraction_point*zeta_prime
            # Store the diffraction point image
            paths.set_vertex(depth, p, diffraction_occurred)

            depth += 1
            active &= depth <= max_depth

        return valid_candidate

    @dr.syntax
    def _backtrack(self,
                   mi_scene: mi.Scene,
                   paths: PathsBuffer,
                   diffraction_enabled: bool,
                   diffraction_lit_region: bool,
                   paths_targets: mi.Point3f,
                   sf_source: mi.Point3f,
                   sf_start_depth: mi.UInt,
                   valid_candidate: mi.Bool,
                   mirror) -> mi.Bool:
        r"""
        Traces backwards from the targets to the images of the sources

        This function assumes that ``_compute_images()`` has already been
        executed.

        When backtracking, this function does the following:
        * It computes the path vertices, i.e., the final intersection point
        of valid candidates with the scene
        * It updates the ``valid_candidate`` array by flagging as invalid
        candidates that are occluded

        :param mi_scene: Mitsuba scene
        :param paths: Candidate paths
        :param diffraction_enabled: Flag indicating if diffraction is enabled
        :param diffraction_lit_region: Flag indicating if diffraction in the
        lit region is enabled
        :param paths_targets: Positions of the targets
        :param sf_source: Positions of the sources of the specular suffixes
        :param sf_start_depth: Depths at which the specular chain starts
        :param valid_candidate: Flags specifying candidates marked as valid

        :return: Updated ``valid_candidate`` array
        """

        max_depth = paths.max_depth

        # Diffracting wedges
        wedges = None
        t0 = None
        n_illum_region = None
        if diffraction_enabled:
            wedges = paths.diffracting_wedges
            # Tangent vectors to the 0-face of the wedges
            t0 = dr.cross(wedges.n0, wedges.e_hat)
            n_illum_region = dr.zeros(mi.Vector3f, paths.buffer_size)
            # To avoid leakage that occurs with diffraction in some setup,
            # a small offset is added to the ray target and vertex
            # when diffraction occurs
            edge_diffraction = wedges.prim0 == wedges.primn
            ne = dr.select(edge_diffraction, mi.Vector3f(0),
                           dr.normalize(wedges.n0 + wedges.nn))
        else:
            ne = mi.Vector3f(0)

        active = dr.copy(valid_candidate)
        depth = dr.full(mi.UInt, max_depth, paths.buffer_size)
        was_none = dr.full(mi.Bool, True, paths.buffer_size)
        was_diffraction = dr.full(mi.Bool, False, paths.buffer_size)
        vertex = dr.copy(paths_targets)
        normal = dr.zeros(mi.Normal3f, paths.buffer_size)
        # Temporary copy to avoid write-after-read in the symbolic loop.
        paths_base = PathsBufferBase.from_paths_buffer(paths)

        # Change against stock: the candidates that use the mirror test with
        # a threshold from the neighbouring facets' normals.
        # (No `if` statement here: with `dr.syntax`, a name first assigned
        # inside an `if` block is not visible after it.)
        use_mesh = mirror is not None
        num_paths = paths.buffer_size
        mesh = mirror[0] if use_mesh else None
        on_mesh_any = mirror[1] if use_mesh\
            else dr.full(mi.Bool, False, num_paths)
        mirror_found = mirror[2] if use_mesh\
            else dr.full(mi.Bool, False, num_paths)
        mirror_point = mirror[3] if use_mesh\
            else dr.zeros(mi.Point3f, num_paths)
        was_on_mesh = dr.full(mi.Bool, False, num_paths)

        while dr.hint(active, mode=self.loop_mode):

            int_type = paths.get_interaction_type(depth, active)
            # If the depth is `sf_start_depth-1`, then this is the first segment
            # of the specular suffix
            first_segment = depth == (sf_start_depth-1)

            specular_reflection = int_type == InteractionType.SPECULAR
            refraction = int_type == InteractionType.REFRACTION
            diffraction = int_type == InteractionType.DIFFRACTION
            none = (int_type == InteractionType.NONE) & ~first_segment
            valid_inter = active & ~none

            # Shoot a ray towards:
            # - The image of the source if the intersection is a specular
            # reflection or refraction
            # - The diffraction point if the intersection is a diffraction
            # - The source of the specular suffix if this is the first segment
            # of the specular suffix
            ray_target = paths_base.get_vertex(depth, valid_inter)
            ray_target = dr.select(first_segment, sf_source, ray_target)

            # Adds a small offset to the ray target and vertex to avoid leakage
            # that occurs with diffraction in some setup
            ray_target_offset = dr.select(diffraction, ray_target + 1e-3*ne,
                                          ray_target)
            vertex_offset = dr.select(was_diffraction, vertex + 1e-3*ne, vertex)

            # Spawn a ray from the current vertex towards `ray_target`.
            # To avoid ray leakage in case where the path vertex is located
            # exactly at the intersection between two perpendicular shapes, a
            # small offset is added to the ray target along the corresponding
            # normal
            normal_image = paths_base.get_primitive_props(
                depth, return_normal=True, return_vertices=False,
                active=valid_inter
            )
            k = vertex - ray_target
            ray = spawn_ray_to(vertex_offset,
                               offset_p(ray_target_offset, k, normal_image),
                               normal)

            # The intersection point of `ray` with the scene is the path next
            # vertex if this is a specular reflection or refraction.
            # If this is a diffraction or the first segment of the specular
            # suffix, then there should be no intersection at it would indicate
            # that either the path is occluded.
            should_not_intersect = diffraction | first_segment
            si_scene = mi_scene.ray_intersect(ray,
                                              ray_flags=mi.RayFlags.Minimal,
                                              coherent=True,
                                              active=valid_inter)
            next_vertex = dr.select(should_not_intersect, ray_target,
                                    si_scene.p)
            # Check that the intersection is valid.
            reached = si_scene.is_valid() ^ should_not_intersect

            # Change against stock: the path vertex is the mirror point found
            # on the facet. The path is kept if the facet holds a mirror point
            # and nothing blocks the ray from the target, and the ray from the
            # source, before the mirror point.
            on_mesh = dr.full(mi.Bool, False, num_paths)
            if use_mesh:
                on_mesh = on_mesh_any & specular_reflection & (depth == 1)\
                    & active
                next_vertex = dr.select(on_mesh, mirror_point, next_vertex)
                clear_target = ~si_scene.is_valid()\
                    | (si_scene.t >= dr.norm(mirror_point - vertex)
                       - mesh.blocking_tolerance)
                reached = dr.select(on_mesh, mirror_found & clear_target,
                                    reached)
                from_source = was_on_mesh & first_segment & active
                ray_source = spawn_ray_towards(sf_source, vertex)
                si_source = mi_scene.ray_intersect(
                    ray_source, ray_flags=mi.RayFlags.Minimal, coherent=True,
                    active=from_source)
                clear_source = ~si_source.is_valid()\
                    | (si_source.t >= dr.norm(vertex - sf_source)
                       - mesh.blocking_tolerance)
                reached = dr.select(from_source, clear_source, reached)

            valid_inter &= reached

            # Flag indicating that the expected triangle was hit
            expected_shape = paths_base.get_shape(depth, valid_inter)
            si_shape = dr.reinterpret_array(mi.UInt, si_scene.shape)
            expected_prim_ind = paths_base.get_primitive(depth, valid_inter)
            hit_expected_prim = (expected_shape == si_shape) \
                                & (expected_prim_ind == si_scene.prim_index)

            # If a different triangle was hit, check if it would have produced
            # the same image (i.e. it is coplanar with the original)
            check_image = valid_inter & ~hit_expected_prim & specular_reflection

            expected_shape_ptr = dr.reinterpret_array(mi.MeshPtr,
                                                      expected_shape)
            expected_f = expected_shape_ptr.face_indices(expected_prim_ind,
                                                         check_image)
            expected_n = expected_shape_ptr.face_normal(expected_prim_ind,
                                                        check_image)
            # Any point on the triangle works
            expected_p = expected_shape_ptr.vertex_position(expected_f[0],
                                                            check_image)

            # Compute the image of the image through the expected triangle
            exp_img_img = ray_target - 2 *\
                dr.dot((ray_target - expected_p), expected_n) * expected_n
            # Same through the triangle actually being hit
            new_img_img = ray_target - 2 *\
                dr.dot((ray_target - si_scene.p), si_scene.n) * si_scene.n

            valid_specular = specular_reflection & (
                hit_expected_prim
                | (dr.squared_norm(exp_img_img - new_img_img) < 1e-4)
            )
            # Change against stock: a reflection off the registered mesh has
            # been tested above
            valid_specular |= on_mesh
            # Refractions don't affect path geometry, so they are always valid
            valid_inter &= valid_specular | refraction | should_not_intersect

            # Check the segment length is above a pre-defined threshold
            length = dr.select(should_not_intersect | on_mesh,
                               dr.norm(vertex - next_vertex),
                               si_scene.t)
            valid_inter &= (length > MIN_SEGMENT_LENGTH)

            if diffraction_enabled:
                # In case of diffraction, then the interaction is valid only if
                # both endpoints of the segment are on the exterior of the
                # wedge.
                # Incident ray
                valid_diffraction_src = dr.dot(-k, wedges.n0) > EPSILON_FLOAT
                valid_inter &= ~was_diffraction | valid_diffraction_src
                # Diffracted ray
                if diffraction_lit_region:
                    valid_diffraction_tgt =\
                        (dr.dot(k, wedges.n0) > EPSILON_FLOAT)\
                        | (dr.dot(k, wedges.nn) > EPSILON_FLOAT)
                else:
                    # Ensure the target is not on the same side of the wedge as
                    # the source. This is necessary for the target not to be in
                    # the illuminated region.
                    valid_diffraction_tgt =\
                        (dr.dot(k, wedges.nn) > EPSILON_FLOAT)\
                        & (dr.dot(k, wedges.n0) < -EPSILON_FLOAT)
                valid_inter &= ~diffraction | valid_diffraction_tgt

                if not diffraction_lit_region:
                    # Normal to the plane containing the diffracted ray and the
                    # edge. This plane is used to check that the diffracted ray
                    # is not in the illuminated region. As we backtrack, we
                    # check that the source is in the shadow region of the
                    # target (reciprocal).
                    n_illum_region_ = dr.cross(k, wedges.e_hat)
                    n_illum_region = dr.select(
                        diffraction,
                        dr.sign(dr.dot(n_illum_region_, t0))*n_illum_region_,
                        n_illum_region)
                    in_shadow_region =\
                        dr.dot(n_illum_region, -k) > EPSILON_FLOAT
                    valid_inter &= ~was_diffraction | in_shadow_region

            # If the intersection if valid, then stores the interaction point
            # as the path vertex, update the direction of arrival as well as
            # the shape and primitive indices
            paths.set_vertex(depth, next_vertex, valid_inter)
            # Update the angle of arrival if this is the last segment of the
            # specular suffix
            paths.set_angles_rx(ray.d, valid_inter & was_none)
            # (Change against stock: a reflection off the registered mesh
            # keeps the facet of its candidate.)
            paths.set_shape(depth,
                            dr.select(on_mesh, expected_shape, si_shape),
                            valid_inter & ~should_not_intersect)
            paths.set_primitive(depth,
                                dr.select(on_mesh, expected_prim_ind,
                                          si_scene.prim_index),
                                valid_inter & ~should_not_intersect)
            # If the intersection is not valid, discard the candidate
            # If there was no intersection (none == True), then we did not
            # enter yet the specular suffix
            valid_candidate &= valid_inter | none

            active &= (depth >= sf_start_depth) & valid_candidate
            depth -= 1

            vertex = dr.select(valid_inter, next_vertex, vertex)
            if diffraction_enabled:
                normal = dr.select(valid_inter,
                                dr.select(diffraction, wedges.n0, si_scene.n),
                                normal)
            else:
                normal = dr.select(valid_inter, si_scene.n, normal)
            was_none = dr.copy(none)
            was_diffraction = dr.copy(diffraction)
            was_on_mesh = on_mesh & valid_inter

        # If the candidate is valid, then update the direction of depature
        specular_chain = (sf_start_depth == 1) & valid_candidate
        vertex = paths.get_vertex(sf_start_depth, specular_chain)
        d_tx = dr.normalize(vertex - sf_source)
        paths.set_angles_tx(d_tx, specular_chain)

        return valid_candidate
