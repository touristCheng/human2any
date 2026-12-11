"""Build the custom mug models of the sim tasks from a mimicgen checkout.

The mugs of the experiments are ShapeNet mugs from mimicgen (NVlabs/mimicgen 72bd767, NVIDIA
License): mug_1, mug_7 and mug_8 with the texture next to the model, and mug_57 (registered as
customize_mug_5_7) the geometry of mug_7 with the colors of mug_5. A regular pip install of mimicgen
leaves its assets out, so pass a clone. Each model built is checked against the experiments'.

usage: python scripts/setup_object_assets.py MIMICGEN_DIR [--out DIR]
"""
import argparse
import hashlib
import os
import shutil
import xml.etree.ElementTree as ET

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(REPO_DIR, "human2any", "assets", "objects", "customize_objects")
MUG_DIR = "mimicgen/models/robosuite/assets/shapenet_core/mugs"
TEXTURE = "mimicgen/models/robosuite/assets/textures/ceramic.png"

LOCAL_TEXTURE = ('file="../../../textures/ceramic.png"', 'file="./ceramic.png"')
MAT = 'specular="0.4000000000000001" shininess="0.01"'

# name: (mimicgen mug, {file: [(old, new), ...]}, digest of the model used in the experiments)
MUGS = {
    "mug_1": ("34ae0b61", {"model.xml": [LOCAL_TEXTURE]},
              "3ec487440c347436f50802687233754e0620e786d734a1b51c709c7ae355c08d"),
    "mug_7": ("b4ae56d6", {"model.xml": [LOCAL_TEXTURE]},
              "36a5cc54eb9f4d4d62ee0515dfb5f0175af7ec7ba22e8a1ef82a49242c731985"),
    "mug_8": ("3143a4ac", {"model.xml": [LOCAL_TEXTURE]},
              "e56dcbfecba2cdc142b5624035be65fe55befa6a19f37c3de4184eae6dbe83e9"),
    "mug_57": ("b4ae56d6", {
        "model.xml": [
            LOCAL_TEXTURE,
            ('model="b4ae56d6"', 'model="mug_57"'),
            ('"tex-b4ae56d6"', '"tex-mug_57"'),
            ('<material name="b4ae56d6"', '<material name="mug_57"'),
            # mug_5's colors: model_normalized_1 dark red instead of yellow (and an unused black)
            (f'<material name="material_0_24" {MAT} rgba="1 1 0 1.0" />'
             f'<material name="material_1_24" {MAT} rgba="1 1 1 1.0" />',
             f'<material name="material_0_0" {MAT} rgba="0 0 0 1.0" />'
             f'<material name="material_0_24" {MAT} rgba="1 1 1 1.0" />'
             f'<material name="material_1_24" {MAT} rgba="0.4 0 0 1.0" />'),
            ('mesh="model_normalized_0_vis" conaffinity="0" contype="0" group="1" material="material_1_24"',
             'mesh="model_normalized_0_vis" conaffinity="0" contype="0" group="1" material="material_0_24"'),
            ('mesh="model_normalized_1_vis" conaffinity="0" contype="0" group="1" material="material_0_24"',
             'mesh="model_normalized_1_vis" conaffinity="0" contype="0" group="1" material="material_1_24"'),
        ],
        "visual/material_0.mtl": [("Kd 1.00000000 1.00000000 0.00000000", "Kd 1.00000000 1.00000000 1.00000000")],
    }, "0ac2f5ad24aa9b2156d05b9f0213af2d1c2c43cc8e33c744dc345142caf1ebef"),
}


def model_digest(model_dir):
    """sha256 of model.xml (canonical form) and of every file it references."""
    xml_file = os.path.join(model_dir, "model.xml")
    digest = hashlib.sha256(ET.canonicalize(from_file=xml_file, strip_text=True).encode())
    for name in sorted({el.get("file") for el in ET.parse(xml_file).iter() if el.get("file")}):
        with open(os.path.join(model_dir, name), "rb") as f:
            digest.update(name.encode() + hashlib.sha256(f.read()).digest())
    return digest.hexdigest()


def build(mimicgen_dir, out_dir, name):
    mug, edits, expected = MUGS[name]
    tmp = os.path.join(out_dir, f".{name}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(os.path.join(mimicgen_dir, MUG_DIR, mug), tmp)
    shutil.copy(os.path.join(mimicgen_dir, TEXTURE), os.path.join(tmp, "ceramic.png"))
    for file_name, replacements in edits.items():
        path = os.path.join(tmp, file_name)
        text = open(path).read()
        for old, new in replacements:
            if old not in text:
                raise ValueError(f"{name}: {old!r} not in {file_name} of mimicgen mug {mug}")
            text = text.replace(old, new)
        with open(path, "w") as f:
            f.write(text)
    if model_digest(tmp) != expected:
        raise ValueError(f"{name} differs from the model of the experiments; is {mimicgen_dir} at 72bd767?")
    os.rename(tmp, os.path.join(out_dir, name))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mimicgen_dir", help="clone of NVlabs/mimicgen")
    parser.add_argument("--out", default=DEFAULT_OUT, help=f"default: {os.path.relpath(DEFAULT_OUT, REPO_DIR)}")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name in MUGS:
        if os.path.exists(os.path.join(args.out, name)):
            print(f"{name}: exists, skipped")
            continue
        build(args.mimicgen_dir, args.out, name)
        print(f"{name}: built from mimicgen mug {MUGS[name][0]}")


if __name__ == "__main__":
    main()
