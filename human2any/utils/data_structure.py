from collections import namedtuple

objDesc = namedtuple("objDesc", ["pb_name", "pose"])
# just for one object

mpDesc = namedtuple("mpDesc", ["attachments", "state_desc", "start_eef_pose", "target_eef_pose"])

# state_desc is a list that contains a lot of obj_desc
# mp_desc is for generating one motion segments


Particle = namedtuple("Particle", ["mean_samp", "grad"])

Skill = namedtuple("Skill", ["type", "moving_obj", "static_obj",
                             "ignore_p0", "ignore_p1"]) ## type: attach/detach
ObjModel = namedtuple("ObjModel", ["pts", "aabb", "offset"])
