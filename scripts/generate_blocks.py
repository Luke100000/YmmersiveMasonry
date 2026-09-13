import json
import os
import platform
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from utils import (
    load_np,
    get_gaussian_kernel,
    to_light_kernel,
    generate_light,
    offset_rotate_image,
    get_random_height_shading,
    soft_light,
    median_hex_color,
)

is_linux = platform.system().lower() == "linux"

hytale_base_path = (
    Path(os.environ["HYTALE_PATH"])
    if "HYTALE_PATH" in os.environ
    else Path.home() / (
        ".var/app/com.hypixel.HytaleLauncher/data/Hytale"
        if is_linux
        else "AppData/Roaming/Hytale"
    )
)

hytale_assets_path = (
        hytale_base_path
        / "install/release/package/game/latest/Assets.zip"
)


@dataclass
class Block:
    texture: str
    resources: list[str]
    reference: str
    pattern: str

    roundness: float = 1.0
    bevel: float = 1.0

    balance: float = 0.25
    light_strength: float = 1.25
    multiplier_strength: float = 1.0
    height_shading: float = 0.25

    light: tuple[float, float] = (1.0, 1.1)


def get_masonry_blocks():
    blocks = []
    for texture, resources, reference, strength in [
        ("Aqua", ["#Rock_Aqua", "#Rock_Aqua_Brick"], "Rock_Aqua_Brick", 1.0),
        ("Basalt", ["#Rock_Basalt", "#Rock_Basalt_Brick"], "Rock_Basalt_Brick", 1.0),
        ("Calcite", ["#Rock_Calcite", "#Rock_Calcite_Brick"], "Rock_Calcite_Brick", 1.0),
        ("Chalk", ["#Rock_Chalk", "#Rock_Chalk_Brick"], "Rock_Chalk_Brick", 1.2),
        ("Crystal_Cyan", ["Rock_Crystal_Cyan_Block"], "Rock_Crystal_Cyan_Block", 1.7),
        ("Crystal_Green", ["Rock_Crystal_Green_Block"], "Rock_Crystal_Green_Block", 1.5),
        ("Crystal_Pink", ["Rock_Crystal_Pink_Block"], "Rock_Crystal_Pink_Block", 1.6),
        ("Crystal_Yellow", ["Rock_Crystal_Yellow_Block"], "Rock_Crystal_Yellow_Block", 1.4),
        ("Marble", ["#Rock_Marble", "#Rock_Marble_Brick"], "Rock_Marble_Brick", 0.9),
        ("Stone", ["#Rock_Stone", "#Rock_Stone_Brick"], "Rock_Stone_Brick", 1.0),
        ("Sandstone", ["#Rock_Sandstone", "#Rock_Sandstone_Brick"], "Rock_Sandstone_Brick", 1.0),
        ("Sandstone_Red", ["#Rock_Sandstone_Red", "#Rock_Sandstone_Red_Brick"], "Rock_Sandstone_Red_Brick", 1.0),
        ("Sandstone_White", ["#Rock_Sandstone_White", "#Rock_Sandstone_White_Brick"], "Rock_Sandstone_Brick", 1.0),
        ("Snow", ["Soil_Snow", "#Soil_Snow_Brick"], "Soil_Snow_Brick", 1.3),
        ("Ash", ["Soil_Ash"], "Soil_Ash", 0.8),
        ("Clay_Brick", ["#Soil_Clay_Brick", "Soil_Clay"], "Soil_Clay_Brick", 1.0),
        ("Dirt", ["Soil_Dirt"], "Soil_Dirt", 0.9),
    ]:

        new_blocks = [
            Block(
                texture=texture,
                resources=resources,
                reference=reference,
                pattern="Large_Chevron",
                light_strength=1.25,
                height_shading=0.25,
                multiplier_strength=0.1,
            ),
            Block(texture=texture, resources=resources, reference=reference, pattern="Crosshatch"),
            Block(
                texture=texture,
                resources=resources,
                reference=reference,
                pattern="Diamond",
                light=(0.1, 1.0),
                roundness=0.6,
                light_strength=1.35,
            ),
            Block(
                texture=texture,
                resources=resources,
                reference=reference,
                pattern="English_Bricks",
                balance=-0.5,
                multiplier_strength=0.2,
                height_shading=0.35,
                light_strength=1.2,
            ),
            Block(
                texture=texture,
                resources=resources,
                reference=reference,
                pattern="Flemish_Bricks",
                balance=-0.5,
                multiplier_strength=0.25,
                height_shading=0.25,
                light_strength=1.0,
            ),
            Block(
                texture=texture,
                resources=resources,
                reference=reference,
                pattern="Herringbone",
                light=(0.1, 1.0),
                roundness=0.75,
                light_strength=1.35,
            ),
            Block(
                texture=texture,
                resources=resources,
                reference=reference,
                pattern="Hexagonal",
                light=(1.0, 0.1),
                height_shading=0.15,
                light_strength=1.35,
            ),
            Block(texture=texture, resources=resources, reference=reference, pattern="Hopscotch"),
            Block(
                texture=texture,
                resources=resources,
                reference=reference,
                pattern="Old_English",
                light=(0.1, 1.0),
                roundness=0.5,
                multiplier_strength=0.25,
                height_shading=0.5,
            ),
            Block(texture=texture, resources=resources, reference=reference, pattern="Pattern"),
            Block(
                texture=texture,
                resources=resources,
                reference=reference,
                pattern="Pebble_Bricks",
                balance=-0.3,
                multiplier_strength=0.175,
                height_shading=0.3,
                light_strength=1.4,
            ),
            Block(texture=texture, resources=resources, reference=reference, pattern="Pinwheel"),
            Block(
                texture=texture,
                resources=resources,
                reference=reference,
                pattern="Small_Bricks",
                balance=-0.5,
                multiplier_strength=0.35,
                height_shading=0.25,
                light_strength=1.0,
            ),
            Block(
                texture=texture,
                resources=resources,
                reference=reference,
                pattern="Rocks",
                balance=0.3,
                multiplier_strength=0.15,
                height_shading=0.4,
                light_strength=2.0,
            ),
            Block(
                texture=texture,
                resources=resources,
                reference=reference,
                pattern="Small_Hexagons",
                light=(0.75, 1.0),
                roundness=0.5,
                light_strength=1.25,
                height_shading=0.3,
            ),
            Block(
                texture=texture, resources=resources, reference=reference, pattern="Small_Tiles", roundness=0.6
            ),
            Block(texture=texture, resources=resources, reference=reference, pattern="Stacked_Grid"),
            Block(texture=texture, resources=resources, reference=reference, pattern="Straight_Herringbone"),
            Block(texture=texture, resources=resources, reference=reference, pattern="Tiles"),
            Block(texture=texture, resources=resources, reference=reference, pattern="Windmill"),
        ]

        for block in new_blocks:
            block.light_strength *= strength
            block.light_strength *= 0.6

        blocks.extend(new_blocks)

    return blocks


def get_metalworking_blocks():
    blocks = []
    for texture, resources, reference, strength in [
        ("Gold", ["#Rock_Gold_Brick"], "Rock_Gold_Brick", 1.0),
    ]:
        new_blocks = [
            Block(
                texture=texture,
                resources=resources,
                reference=reference,
                pattern="Large_Chevron",
                light_strength=1.25,
                height_shading=0.25,
                multiplier_strength=0.1,
            ),
            Block(texture=texture, resources=resources, reference=reference, pattern="Crosshatch"),
            Block(
                texture=texture,
                resources=resources,
                reference=reference,
                pattern="Diamond",
                light=(0.1, 1.0),
                roundness=0.6,
                light_strength=1.35,
            ),
            Block(
                texture=texture,
                resources=resources,
                reference=reference,
                pattern="Herringbone",
                light=(0.1, 1.0),
                roundness=0.75,
                light_strength=1.35,
            ),
            Block(
                texture=texture,
                resources=resources,
                reference=reference,
                pattern="Hexagonal",
                light=(1.0, 0.1),
                height_shading=0.15,
                light_strength=1.35,
            ),
            Block(texture=texture, resources=resources, reference=reference, pattern="Hopscotch"),
            Block(texture=texture, resources=resources, reference=reference, pattern="Pattern"),
            Block(texture=texture, resources=resources, reference=reference, pattern="Pinwheel"),
            Block(
                texture=texture,
                resources=resources,
                reference=reference,
                pattern="Small_Bricks",
                balance=-0.5,
                multiplier_strength=0.35,
                height_shading=0.25,
                light_strength=1.0,
            ),
            Block(
                texture=texture,
                resources=resources,
                reference=reference,
                pattern="Small_Hexagons",
                light=(0.75, 1.0),
                roundness=0.5,
                light_strength=1.25,
                height_shading=0.3,
            ),
            Block(
                texture=texture, resources=resources, reference=reference, pattern="Small_Tiles", roundness=0.6
            ),
            Block(texture=texture, resources=resources, reference=reference, pattern="Stacked_Grid"),
            Block(texture=texture, resources=resources, reference=reference, pattern="Straight_Herringbone"),
            Block(texture=texture, resources=resources, reference=reference, pattern="Tiles"),
            Block(texture=texture, resources=resources, reference=reference, pattern="Windmill"),
        ]

        for block in new_blocks:
            block.light_strength *= strength
            block.light_strength *= 0.6

        blocks.extend(new_blocks)

    return blocks


def get_carpentry_blocks():
    blocks = []

    for texture, resources, reference, strength in [
        ("Blackwood", ["Wood_Blackwood_Planks", "#Wood_Blackwood_Trunk"], "Wood_Blackwood_Planks", 1.0),
        ("Darkwood", ["Wood_Darkwood_Planks", "#Wood_Darkwood_Trunk"], "Wood_Darkwood_Planks", 1.0),
        ("Deadwood", ["Wood_Deadwood_Planks", "#Wood_Deadwood_Trunk"], "Wood_Deadwood_Planks", 1.1),
        ("Drywood", ["Wood_Drywood_Planks", "#Wood_Drywood_Trunk"], "Wood_Drywood_Planks", 1.2),
        ("Goldenwood", ["Wood_Goldenwood_Planks", "#Wood_Goldenwood_Trunk"], "Wood_Goldenwood_Planks", 0.95),
        ("Greenwood", ["Wood_Greenwood_Planks", "#Wood_Greenwood_Trunk"], "Wood_Greenwood_Planks", 1.25),
        ("Hardwood", ["Wood_Hardwood_Planks", "#Wood_Hardwood_Trunk"], "Wood_Hardwood_Planks", 1.0),
        ("Lightwood", ["Wood_Lightwood_Planks", "#Wood_Lightwood_Trunk"], "Wood_Lightwood_Planks", 1.25),
        ("Redwood", ["Wood_Redwood_Planks", "#Wood_Redwood_Trunk"], "Wood_Redwood_Planks", 1.0),
        ("Softwood", ["Wood_Softwood_Planks", "#Wood_Softwood_Trunk"], "Wood_Softwood_Planks", 1.1),
        ("Tropicalwood", ["Wood_Tropicalwood_Planks", "#Wood_Tropicalwood_Trunk"], "Wood_Tropicalwood_Planks", 1.35),
    ]:
        new_blocks = [
            Block(
                texture=texture,
                resources=resources,
                reference=reference,
                pattern="Arenberg",
                light=(2.0, 1.0),
                height_shading=0.55,
                roundness=0.75,
            ),
            Block(
                texture=texture,
                resources=resources,
                reference=reference,
                pattern="Chantilly",
                height_shading=0.35,
                light_strength=0.7,
                roundness=0.75,
            ),
            Block(
                texture=texture,
                resources=resources,
                reference=reference,
                pattern="Chevron",
                light_strength=1.1,
                height_shading=0.2,
            ),
            Block(
                texture=texture,
                resources=resources,
                reference=reference,
                pattern="Cube",
                height_shading=0.4,
            ),
            Block(
                texture=texture,
                resources=resources,
                reference=reference,
                pattern="Double_Herringbone",
                light=(0.1, 1.0),
                roundness=0.75,
                light_strength=1.35,
                height_shading=0.2,
            ),
            Block(
                texture=texture,
                resources=resources,
                reference=reference,
                pattern="Mosaic",
                light_strength=0.75,
                roundness=0.1,
                height_shading=0.4,
            ),
            Block(
                texture=texture,
                resources=resources,
                reference=reference,
                pattern="Panel",
                height_shading=0.55,
            ),
            Block(
                texture=texture,
                resources=resources,
                reference=reference,
                pattern="Parquet",
                light_strength=1.0,
                height_shading=0.1,
                multiplier_strength=0.3,
            ),
            Block(
                texture=texture,
                resources=resources,
                reference=reference,
                pattern="Strips",
                balance=0.35,
                light_strength=2.25,
                multiplier_strength=0.25,
                height_shading=0.0,
            ),
            Block(
                texture=texture,
                resources=resources,
                reference=reference,
                pattern="Thin_Herringbone",
                light_strength=0.8,
                roundness=0.5,
                height_shading=0.2,
                multiplier_strength=0.15,
            ),
            Block(
                texture=texture,
                resources=resources,
                reference=reference,
                pattern="Versailles",
                height_shading=0.4,
                roundness=0.1,
                light_strength=0.6,
                light=(2, 1),
            ),
            Block(
                texture=texture,
                resources=resources,
                reference=reference,
                pattern="Weaves",
                height_shading=0.45,
                roundness=0.5,
                light_strength=0.75,
                light=(2, 1),
            ),
        ]

        for block in new_blocks:
            block.light_strength *= strength
            block.light_strength *= 0.2
            block.roundness *= 0.4

        blocks.extend(new_blocks)

    return blocks


def read_language_file(path: Path) -> dict[str, str]:
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    lang_dict = {}
    for line in lines:
        if "=" in line:
            key, value = line.split("=", 1)
            lang_dict[key.strip()] = value.strip()
    return lang_dict


def load_resource_types_from_hytale(reference: str) -> list:
    if not hytale_assets_path.exists():
        raise FileNotFoundError(f"Hytale assets not found at {hytale_assets_path}")

    with zipfile.ZipFile(hytale_assets_path) as zf:
        target_file = None
        for file_info in zf.namelist():
            if file_info.startswith("Server/Item/Items/") and file_info.endswith(f"{reference}.json"):
                target_file = file_info
                break

        if not target_file:
            raise FileNotFoundError(f"Reference file not found: {reference}")

        with zf.open(target_file) as f:
            content = json.load(f)
            return content.get("ResourceTypes", [])


def main(blocks: list[Block], pack: str, material: str, generate_intermediate: bool = False):
    gather_type = "Woods" if material == "Wood" else "Rocks"
    pack_root = Path(__file__).parent.parent.parent / pack / "src/main/resources"
    textures_path = "Common/BlockTextures"
    icons_path = "Common/Icons/ItemsGenerated/Variants"
    files_path = "Server/Item/Items/Variants"
    resources_path = "Server/Item/ResourceTypes"
    resource_groups_path = "Server/Item/ResourceGroups"
    language_path = "Server/Languages/en-US/variants.lang"

    assets_root = Path(__file__).parent / "assets"

    shutil.rmtree(pack_root / files_path, ignore_errors=True)
    shutil.rmtree(pack_root / icons_path, ignore_errors=True)
    shutil.rmtree(pack_root / textures_path, ignore_errors=True)
    shutil.rmtree(pack_root / resources_path, ignore_errors=True)
    shutil.rmtree(pack_root / resource_groups_path, ignore_errors=True)

    (pack_root / files_path).mkdir(parents=True, exist_ok=True)
    (pack_root / icons_path).mkdir(parents=True, exist_ok=True)
    (pack_root / textures_path).mkdir(parents=True, exist_ok=True)
    (pack_root / resources_path).mkdir(parents=True, exist_ok=True)
    (pack_root / resource_groups_path).mkdir(parents=True, exist_ok=True)

    if generate_intermediate:
        (assets_root / "intermediate").mkdir(parents=True, exist_ok=True)

    templates = {
        k: (assets_root / f"templates/{k}.json").read_text(encoding="utf-8")
        for k in ("Block", "Half", "Stairs")
    }

    resource_template = (assets_root / f"templates/ResourceType_{pack}.json").read_text(encoding="utf-8")

    language = read_language_file(pack_root / language_path)

    # Generate a resource type per material
    textures = set(block.texture for block in blocks)
    for texture in textures:
        recipe_path = pack_root / resources_path / f"{pack}_{texture}.json"
        recipe_path.write_text(resource_template)

    # Generate a resource group per material
    resources = {block.texture: block.resources for block in blocks}
    for texture, resources in resources.items():
        group_data = {
            "ResourceType": {
                "Id": f"{pack}_{texture}"
            },
            "Resources": []
        }
        for resource in resources:
            key = "ResourceTypeId" if resource.startswith("#") else "ItemId"
            group_data["Resources"].append({key: resource.lstrip("#")})

        group_path = pack_root / resource_groups_path / f"{pack}_{texture}.json"
        group_path.write_text(json.dumps(group_data, indent=2))

    # Load resource types for all blocks
    reference_to_resource_types = {}
    with zipfile.ZipFile(hytale_assets_path) as zf:
        item_to_path = {}
        for file_path in zf.namelist():
            if file_path.startswith("Server/Item/Items/"):
                file_name = os.path.basename(file_path).replace(".json", "")
                item_to_path[file_name] = file_path

        # Verify all references were loaded
        references = {block.reference for block in blocks}
        for ref in references:
            with zf.open(item_to_path[ref]) as f:
                content = json.load(f)
                reference_to_resource_types[ref] = content.get("ResourceTypes", [])

    for block in blocks:
        image = load_np(assets_root / "textures" / f"{block.texture}.png")
        if image is None:
            raise FileNotFoundError(f"Texture not found: {block.texture}")

        offset = load_np(assets_root / "patterns" / f"{block.pattern}_Offset.png", 0.0)
        light = load_np(assets_root / "patterns" / f"{block.pattern}_Light.png", None)
        invert = load_np(assets_root / "patterns" / f"{block.pattern}_Invert.png", 0.0)[
                 :, :, 0
                 ]

        # Generate light if missing
        if light is None:
            kernel = (
                    get_gaussian_kernel(sigma=2.0 * block.roundness, r=5) * block.bevel * 2
                    + get_gaussian_kernel(sigma=block.roundness, r=5) * block.bevel * 1.5
                    + get_gaussian_kernel(sigma=0.5, r=5)
            )
            light_kernel = to_light_kernel(kernel, light=block.light)
            light = generate_light(offset, light_kernel)
        else:
            light = light[..., 0]

        # Save debug light image
        if generate_intermediate:
            Image.fromarray((light * 255).astype(np.uint8)).save(
                assets_root
                / "intermediate"
                / f"{block.texture}_{block.pattern}_Light.png"
            )

        # Apply inversion
        light[invert > 0.5] = 1.0 - light[invert > 0.5]

        # Rebalance light
        light[light > 0.5] = 0.5 + (light[light > 0.5] - 0.5) * max(
            0.0, min(1.0, 1 - block.balance)
        )
        light[light < 0.5] = 0.5 - (0.5 - light[light < 0.5]) * max(
            0.0, min(1.0, 1 + block.balance)
        )

        # Apply offset
        image = offset_rotate_image(image, offset)

        # Apply random height shading
        height = load_np(assets_root / "patterns" / f"{block.pattern}_Height.png", None)
        if height is None:
            height = get_random_height_shading(offset)
        else:
            height = height[..., 0]
        image = soft_light(
            image, height * block.height_shading + (1 - block.height_shading) * 0.5
        )

        # Apply soft light blending
        for it in range(int(block.light_strength)):
            image = soft_light(image, light)
        rest = block.light_strength % 1
        if rest > 0:
            image = soft_light(image, light * rest + (1 - rest) * 0.5)

        # Apply hard shadows
        multiplier = load_np(assets_root / "patterns" / f"{block.pattern}_Multiply.png")
        if multiplier is not None:
            image[:, :, :3] *= multiplier[:, :, 0:1] * block.multiplier_strength + (
                    1 - block.multiplier_strength
            )

        # Save image
        texture = f"{block.texture}_{block.pattern}"
        Image.fromarray((image * 255).astype(np.uint8)).save(
            pack_root / textures_path / f"{texture}.png"
        )

        # Estimate particle color
        color = median_hex_color(image)

        # Fake icon until proper renderer is available
        Image.fromarray((image * 255).astype(np.uint8)).resize(
            (64, 64), resample=Image.Resampling.NEAREST
        ).save(pack_root / icons_path / f"{texture}.png")

        image[:16, 16:, 3] = 0.0
        Image.fromarray((image * 255).astype(np.uint8)).resize(
            (64, 64), resample=Image.Resampling.NEAREST
        ).save(pack_root / icons_path / f"{texture}_Stairs.png")

        image[:16, :, 3] = 0.0
        image[8:24, :, :] = image[16:, :, :]
        image[-8:, :, 3] = 0.0
        Image.fromarray((image * 255).astype(np.uint8)).resize(
            (64, 64), resample=Image.Resampling.NEAREST
        ).save(pack_root / icons_path / f"{texture}_Half.png")

        # Generate blocks
        for shape, template in templates.items():
            identifier = texture if shape == "Block" else f"{texture}_{shape}"
            path = pack_root / files_path / f"{identifier}.json"

            # Apply template replacements
            content = (
                template.replace("{name}", identifier)
                .replace("{parent}", texture)
                .replace("{pack}", pack)
                .replace("{texture}", block.texture)
                .replace("{pattern}", block.pattern)
                .replace("{color}", color)
                .replace("{material}", material)
                .replace("{gather_type}", gather_type)
            )

            # The block has the reference blocks resource types as well
            if shape == "Block":
                block_data = json.loads(content)
                block_data["ResourceTypes"].extend(reference_to_resource_types[block.reference])
                content = json.dumps(block_data, indent=2)

            path.write_text(content)

        # Generate language entries
        display_name = f"{block.texture.replace("_", " ")} {block.pattern.replace("_", " ")}"
        language[texture + ".name"] = f"{display_name}"
        language[texture + "_Half.name"] = f"{display_name} Half"
        language[texture + "_Stairs.name"] = f"{display_name} Stairs"

    # Save language file
    lang_lines = [f"{key} = {value}" for key, value in language.items()]
    (pack_root / language_path).write_text("\n".join(lang_lines), encoding="utf-8")


if __name__ == "__main__":
    main(get_masonry_blocks(), "YmmersiveMasonry", "Stone")
    main(get_carpentry_blocks(), "YmmersiveCarpentry", "Wood")
    main(get_metalworking_blocks(), "YmmersiveMetalwork", "Metal")
