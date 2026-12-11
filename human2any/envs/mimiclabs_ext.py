# The object classes and ObjectState.check_ontop below are copied from mimiclabs
# (https://github.com/GaTech-RL2/mimiclabs), MIT License; see THIRD_PARTY_NOTICES.md.
"""human2any tasks on public mimiclabs.

The sim experiments ran on a version of mimiclabs that adds task files, custom objects and a few
env changes to public mimiclabs (GaTech-RL2/mimiclabs, 0b81d7e). This module adds those to an
unmodified public mimiclabs:

- Human2Any_Lab{2,6,8}_Tabletop_Manipulation: the lab problems with the table size and offset of
  the experiments, LIBERO's BDDL region parsing (instead of mimiclabs' get_regions) and
  a 5 cm instead of 3 cm xy tolerance for "on top"; the last two only apply inside these envs
- the custom objects of the experiments (bowl, mugs, ball, CreamCheeseRot, WoodenCabinetRelaxed), a
  mug tree whose hang region reaches 10 cm lower, and a microwave whose "open" range is narrower

Importing it registers them under the names used by the task files in human2any_suite/. The custom
object models are read from $HUMAN2ANY_OBJECT_ASSETS (default: human2any/assets/objects, which has
the bowl; scripts/setup_object_assets.py builds the mugs there from mimicgen's).
"""

import contextlib
import os
import re
import types
import xml.etree.ElementTree as ET

import numpy as np
from robosuite.models.objects import BallObject, MujocoXMLObject

# mimiclabs first: it imports libero.libero.envs without running its __init__ (which needs gym),
# and the libero imports below then reuse that module
import mimiclabs.mimiclabs.envs  # noqa: F401  registers the mimiclabs problems and objects
import libero.libero.envs.bddl_utils as libero_bddl_utils
from libero.libero.envs.base_object import OBJECTS_DICT, register_object
from libero.libero.envs.objects.articulated_objects import WoodenCabinet
from libero.libero.envs.objects.hope_objects import CreamCheese

import mimiclabs.mimiclabs.envs.bddl_base_domain as bddl_base_domain
import mimiclabs.mimiclabs.envs.bddl_utils as mimiclabs_bddl_utils
from mimiclabs.mimiclabs.envs.bddl_base_domain import TASK_MAPPING, BDDLBaseDomain, register_problem
from mimiclabs.mimiclabs.envs.object_states.base_object_states import ObjectState
from mimiclabs.mimiclabs.envs.objects.articulated_objects import Microwave3
from mimiclabs.mimiclabs.envs.objects.generated_objects import MugTree
from mimiclabs.mimiclabs.envs.regions import REGION_SAMPLERS

if "customize_bowl_5" in OBJECTS_DICT:
    raise ImportError("human2any.envs.mimiclabs_ext is meant for public mimiclabs (0b81d7e); "
                      "the mimiclabs in use already defines the human2any objects")

ASSET_DIR = os.environ.get(
    "HUMAN2ANY_OBJECT_ASSETS",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "objects"))


@contextlib.contextmanager
def _swapped(module, name, value):
    old = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, old)


# ----------------------------------------------------------------------------- problems

class _ObjectState(ObjectState):
    def check_ontop(self, other):
        this_object = self.env.get_object(self.object_name)
        this_object_position = self.env.sim.data.body_xpos[
            self.env.obj_body_id[self.object_name]
        ]
        other_object = self.env.get_object(other.object_name)
        other_object_position = self.env.sim.data.body_xpos[
            self.env.obj_body_id[other.object_name]
        ]
        return (
            (this_object_position[2] <= other_object_position[2])
            and self.check_contact(other)
            and (
                np.linalg.norm(this_object_position[:2] - other_object_position[:2])
                < 0.05  # mimiclabs: 0.03
            )
        )


_mimiclabs_resolve_bddl_file_name = mimiclabs_bddl_utils.resolve_bddl_file_name


def _resolve_bddl_file_name(bddl_file_name):
    # mimiclabs only resolves task files inside a mimiclabs checkout (None otherwise)
    if os.path.exists(bddl_file_name):
        return bddl_file_name
    return _mimiclabs_resolve_bddl_file_name(bddl_file_name)


_NO_SITE = types.SimpleNamespace(size=(0.0, 0.0, 0.0))


class _Human2AnyTabletop(BDDLBaseDomain):
    """Sits between MimicLabs_Tabletop_Manipulation_Base and BDDLBaseDomain in the MRO.

    The experiments set this table size and offset at the end of the tabletop base class __init__,
    after the lab classes had passed their own table offset on as workspace_offset."""

    def __init__(self, bddl_file_name, *args, **kwargs):
        self.table_full_size = (1.0, 1.2, 0.05)
        self.table_offset = (0.24, 0, 0.92)
        with _swapped(mimiclabs_bddl_utils, "get_regions", libero_bddl_utils.get_regions), \
                _swapped(mimiclabs_bddl_utils, "resolve_bddl_file_name", _resolve_bddl_file_name):
            super().__init__(bddl_file_name, *args, **kwargs)

    def _generate_object_state_wrapper(self, *args, **kwargs):
        with _swapped(bddl_base_domain, "ObjectState", _ObjectState):
            return super()._generate_object_state_wrapper(*args, **kwargs)

    def _add_placement_initializer(self):
        # mimiclabs looks up, but no longer uses, the site of each region an object starts in;
        # regions on objects (a mug's contain region) have no site, so the experiments dropped the
        # lookup. Give those regions a placeholder site while the placement is set up.
        missing = {state[2] for state in self.parsed_problem["initial_state"]
                   if state[0] == "in" and state[2] not in self.object_sites_dict}
        for name in missing:
            self.object_sites_dict[name] = _NO_SITE
        try:
            super()._add_placement_initializer()
        finally:
            for name in missing:
                del self.object_sites_dict[name]


# register_problem returns None, so the mimiclabs lab classes are only reachable through
# TASK_MAPPING, and ours are registered after their definition to keep the names bound
class Human2Any_Lab2_Tabletop_Manipulation(TASK_MAPPING["mimiclabs_lab2_tabletop_manipulation"], _Human2AnyTabletop):
    pass


class Human2Any_Lab6_Tabletop_Manipulation(TASK_MAPPING["mimiclabs_lab6_tabletop_manipulation"], _Human2AnyTabletop):
    pass


class Human2Any_Lab8_Tabletop_Manipulation(TASK_MAPPING["mimiclabs_lab8_tabletop_manipulation"], _Human2AnyTabletop):
    pass


for _problem in (Human2Any_Lab2_Tabletop_Manipulation, Human2Any_Lab6_Tabletop_Manipulation,
                 Human2Any_Lab8_Tabletop_Manipulation):
    register_problem(_problem)
    # same region samplers as the mimiclabs lab
    _name = _problem.__name__.lower()
    REGION_SAMPLERS[_name] = REGION_SAMPLERS[_name.replace("human2any", "mimiclabs")]


# ----------------------------------------------------------------------------- objects

@register_object
class MugTreeTallHangRegion(MugTree):
    def _add_hang_region_site(self):
        """
        Adds a hang_region site to the mug tree object.
        This site represents the volume where mugs can hang from the branch,
        extending down to 50% of the tree height.
        """
        _obj = self.get_obj()

        # Calculate hang region size
        # Width and depth based on branch size
        hang_size_x = self.branch_size[0] / 2
        hang_size_y = self.branch_size[0] / 2
        # Height is 50% of tree height
        hang_size_z = self.tree_size[2] / 2 * 0.5 + 0.1  # mimiclabs: no + 0.1

        # Position: centered at branch location, below it
        # Branch x position
        hang_pos_x = self.tree_size[0] / 2 + self.branch_size[0] / 2
        hang_pos_y = 0
        # Position z: below the branch, at half the tree height
        hang_pos_z = (
            self.base_size[2]
            + self.branch_height
            - (self.tree_size[2] + self.base_size[2]) / 2
            - hang_size_z
        )

        site_str = f"<site \
            name='{self.name}_hang_region' \
            type='box' \
            pos='{hang_pos_x} {hang_pos_y} {hang_pos_z}' \
            quat='1 0 0 0' \
            size='{hang_size_x} {hang_size_y} {hang_size_z}' \
            rgba='0 0.8 0 0.' \
            group='0' \
            />"
        site_obj = ET.fromstring(site_str)
        # Append site to root object
        _obj.append(site_obj)


@register_object
class Microwave3NarrowOpen(Microwave3):
    def __init__(self, name="microwave_3", obj_name="microwave_3", joints=[dict(type="free", damping="0.0005")]):
        super().__init__(name, obj_name, joints)
        self.category_name = "microwave3"  # what mimiclabs derives for Microwave3
        self.object_properties["articulation"]["default_open_ranges"] = [-2.094, -1.8]  # mimiclabs: -1.3


@register_object
class CustomizeBall(BallObject):
    def __init__(self, name="ball", obj_name="ball",):
        rgba = [1, 0.5, 0, 1]
        density = 10
        size = [0.01]
        friction = [0.1, 0.001, 0.0001]

        self.category_name = "_".join(
            re.sub(r"([A-Z])", r" \1", self.__class__.__name__).split()
        ).lower()
        self.rotation = (np.pi / 2, np.pi / 2)
        self.rotation_axis = "x"
        self.object_properties = {"vis_site_names": {}}

        super().__init__(name=name,
                         size=size,
                         density=density,
                         rgba=rgba,
                         friction=friction
                         )


@register_object
class CustomizeObject(MujocoXMLObject):
    def __init__(self, name, obj_name, duplicate_collision_geoms, joints=[dict(type="free", damping="0.0005")]):
        super().__init__(
            os.path.join(ASSET_DIR, f"customize_objects/{obj_name}/model.xml"),
            name=name,
            joints=joints,
            obj_type="all",
            duplicate_collision_geoms=duplicate_collision_geoms,
        )
        self.category_name = "_".join(
            re.sub(r"([A-Z])", r" \1", self.__class__.__name__).split()
        ).lower()
        self.rotation = None
        self.rotation_axis = "x"
        self.object_properties = {"vis_site_names": {}}


@register_object
class CustomizeBowlObject(CustomizeObject):
    def __init__(self, name, obj_name, duplicate_collision_geoms, joints=[dict(type="free", damping="0.0005")]):
        super().__init__(
            obj_name=obj_name,
            name=name,
            joints=joints,
            duplicate_collision_geoms=duplicate_collision_geoms,
        )

        self._add_contain_region_site()

    def _add_contain_region_site(self):
        """
        Adds a contain_region site to the bin object.
        This site represents the usable volume inside the bin walls.
        """
        _obj = self.get_obj()

        # Calculate contain region size (inside the walls)
        contain_size_x = 0.03
        contain_size_y = 0.03
        contain_size_z = 0.03

        # Position is centered horizontally and vertically above the base
        contain_pos_z = 0.04

        site_str = f"<site \
              name='{self.name}_contain_region' \
              type='box' \
              pos='0 0 {contain_pos_z}' \
              quat='1 0 0 0' \
              size='{contain_size_x} {contain_size_y} {contain_size_z}' \
              rgba='0.0 0.8 0 0.' \
              group='0' \
              />"
        site_obj = ET.fromstring(site_str)
        # Append site to root object
        _obj.append(site_obj)

    def in_box(self, this_position, other_position):
        """
        Checks whether the object is contained within this SiteObject.
        Useful for when the CompositeObject has holes and the object should
        be within one of the holes. Makes an approximation by treating the
        object as a point, and the SiteObject as an axis-aligned grid.
        Args:
            this_position: 3D position of this SiteObject
            other_position: 3D position of object to test for insertion
        """
        dist = np.linalg.norm(this_position[:2] - other_position[:2])
        return dist < 0.06


@register_object
class CustomizeBowl5(CustomizeBowlObject):
    def __init__(
        self,
        name,
    ):
        super().__init__(
            name=name,
            obj_name="bowl_5",
            duplicate_collision_geoms=False,
            joints=[dict(type="free")],
        )


@register_object
class CustomizeMugObject(CustomizeObject):
    def __init__(self, name, obj_name, duplicate_collision_geoms, joints=[dict(type="free", damping="0.0005")]):
        super().__init__(
            obj_name=obj_name,
            name=name,
            joints=joints,
            duplicate_collision_geoms=duplicate_collision_geoms,
        )

        self._add_contain_region_site()

    def _add_contain_region_site(self):
        """
        Adds a contain_region site to the bin object.
        This site represents the usable volume inside the bin walls.
        """
        _obj = self.get_obj()

        # Calculate contain region size (inside the walls)
        contain_size_x = 0.02
        contain_size_y = 0.02
        contain_size_z = 0.02

        # Position is centered horizontally and vertically above the base
        contain_pos_z = 0.05

        site_str = f"<site \
              name='{self.name}_contain_region' \
              type='box' \
              pos='0.0 -0.02 {contain_pos_z}' \
              quat='1 0 0 0' \
              size='{contain_size_x} {contain_size_y} {contain_size_z}' \
              rgba='0.0 0.8 0 0.' \
              group='0' \
              />"
        site_obj = ET.fromstring(site_str)
        # Append site to root object
        _obj.append(site_obj)


@register_object
class CustomizeMug1(CustomizeMugObject):
    def __init__(
        self,
        name,
    ):
        super().__init__(
            name=name,
            obj_name="mug_1",
            duplicate_collision_geoms=False,
            joints=[dict(type="free")],
        )


@register_object
class CustomizeMug8(CustomizeMugObject):
    def __init__(
        self,
        name,
    ):
        super().__init__(
            name=name,
            obj_name="mug_8",
            duplicate_collision_geoms=False,
            joints=[dict(type="free")],
        )


@register_object
class CustomizeMug7(CustomizeMugObject):
    def __init__(
        self,
        name,
    ):
        super().__init__(
            name=name,
            obj_name="mug_7",
            duplicate_collision_geoms=False,
            joints=[dict(type="free")],
        )


# geometry of mug_7 with the texture of mug_5; registered as customize_mug_5_7
@register_object
class CustomizeMug57(CustomizeMugObject):
    def __init__(
        self,
        name,
    ):
        super().__init__(
            name=name,
            obj_name="mug_57",
            duplicate_collision_geoms=False,
            joints=[dict(type="free")],
        )


@register_object
class CreamCheeseRot(CreamCheese):
    def __init__(self, name="cream_cheese_rot", obj_name="cream_cheese"):
        super().__init__(name, obj_name)
        self.rotation = None
        self.rotation_axis = "x"


@register_object
class WoodenCabinetRelaxed(WoodenCabinet):
    # Drawer counts as closed once qpos reaches this (inclusive), i.e. within
    # 5cm of fully shut on a [-0.16, 0.01] travel.
    close_threshold = -0.05

    def __init__(
        self,
        name="wooden_cabinet_relaxed",
        obj_name="wooden_cabinet",
        joints=[dict(type="free", damping="0.0005")],
    ):
        super().__init__(name, obj_name, joints)

    def is_close(self, qpos):
        return qpos >= self.close_threshold
