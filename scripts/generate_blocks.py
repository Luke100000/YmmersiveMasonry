import shutil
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


@dataclass
class Block:
    texture: str
    resource: str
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
    for texture, resource, strength in [
        ("Aqua", "Rock_Aqua", 1.0),
        ("Basalt", "Rock_Basalt", 1.0),
        ("Calcite", "Rock_Calcite", 1.0),
        ("Chalk", "Rock_Chalk", 1.2),
        ("Crystal_Cyan", "Rock_Crystal_Cyan_Block", 1.7),
        ("Crystal_Green", "Rock_Crystal_Green_Block", 1.5),
        ("Crystal_Pink", "Rock_Crystal_Pink_Block", 1.6),
        ("Crystal_Yellow", "Rock_Crystal_Yellow_Block", 1.4),
        ("Marble", "Rock_Marble", 0.9),
        ("Stone", "Rock_Stone", 1.0),
        ("Sandstone", "Rock_Sandstone", 1.0),
        ("Sandstone_Red", "Rock_Sandstone_Red", 1.0),
        ("Sandstone_White", "Rock_Sandstone", 1.0),
        ("Snow", "Soil_Snow", 1.3),
        ("Ash", "Soil_Ash", 0.8),
        ("Clay_Brick", "Soil_Clay_Bricks", 1.0),
        ("Dirt", "Soil_Dirt", 0.9),
    ]:
        new_blocks = [
            Block(
                texture=texture,
                resource=resource,
                pattern="Large_Chevron",
                light_strength=1.25,
                height_shading=0.25,
                multiplier_strength=0.1,
            ),
            Block(texture=texture, resource=resource, pattern="Crosshatch"),
            Block(
                texture=texture,
                resource=resource,
                pattern="Diamond",
                light=(0.1, 1.0),
                roundness=0.6,
                light_strength=1.35,
            ),
            Block(
                texture=texture,
                resource=resource,
                pattern="English_Bricks",
                balance=-0.5,
                multiplier_strength=0.2,
                height_shading=0.35,
                light_strength=1.2,
            ),
            Block(
                texture=texture,
                resource=resource,
                pattern="Flemish_Bricks",
                balance=-0.5,
                multiplier_strength=0.25,
                height_shading=0.25,
                light_strength=1.0,
            ),
            Block(
                texture=texture,
                resource=resource,
                pattern="Herringbone",
                light=(0.1, 1.0),
                roundness=0.75,
                light_strength=1.35,
            ),
            Block(
                texture=texture,
                resource=resource,
                pattern="Hexagonal",
                light=(1.0, 0.1),
                height_shading=0.15,
                light_strength=1.35,
            ),
            Block(texture=texture, resource=resource, pattern="Hopscotch"),
            Block(
                texture=texture,
                resource=resource,
                pattern="Old_English",
                light=(0.1, 1.0),
                roundness=0.5,
                multiplier_strength=0.25,
                height_shading=0.5,
            ),
            Block(texture=texture, resource=resource, pattern="Pattern"),
            Block(
                texture=texture,
                resource=resource,
                pattern="Pebble_Bricks",
                balance=-0.3,
                multiplier_strength=0.175,
                height_shading=0.3,
                light_strength=1.4,
            ),
            Block(texture=texture, resource=resource, pattern="Pinwheel"),
            Block(
                texture=texture,
                resource=resource,
                pattern="Small_Bricks",
                balance=-0.5,
                multiplier_strength=0.35,
                height_shading=0.25,
                light_strength=1.0,
            ),
            Block(
                texture=texture,
                resource=resource,
                pattern="Rocks",
                balance=0.3,
                multiplier_strength=0.15,
                height_shading=0.4,
                light_strength=2.0,
            ),
            Block(
                texture=texture,
                resource=resource,
                pattern="Small_Hexagons",
                light=(0.75, 1.0),
                roundness=0.5,
                light_strength=1.25,
                height_shading=0.3,
            ),
            Block(
                texture=texture, resource=resource, pattern="Small_Tiles", roundness=0.6
            ),
            Block(texture=texture, resource=resource, pattern="Stacked_Grid"),
            Block(texture=texture, resource=resource, pattern="Straight_Herringbone"),
            Block(texture=texture, resource=resource, pattern="Tiles"),
            Block(texture=texture, resource=resource, pattern="Windmill"),
        ]

        for block in new_blocks:
            block.light_strength *= strength
            block.light_strength *= 0.6

        blocks.extend(new_blocks)

    return blocks

def get_metalworking_blocks():
    blocks = []
    for texture, resource, strength in [
        ("Gold", "Rock_Gold_Brick", 1.0),
    ]:
        new_blocks = [
            Block(
                texture=texture,
                resource=resource,
                pattern="Large_Chevron",
                light_strength=1.25,
                height_shading=0.25,
                multiplier_strength=0.1,
            ),
            Block(texture=texture, resource=resource, pattern="Crosshatch"),
            Block(
                texture=texture,
                resource=resource,
                pattern="Diamond",
                light=(0.1, 1.0),
                roundness=0.6,
                light_strength=1.35,
            ),
            Block(
                texture=texture,
                resource=resource,
                pattern="Herringbone",
                light=(0.1, 1.0),
                roundness=0.75,
                light_strength=1.35,
            ),
            Block(
                texture=texture,
                resource=resource,
                pattern="Hexagonal",
                light=(1.0, 0.1),
                height_shading=0.15,
                light_strength=1.35,
            ),
            Block(texture=texture, resource=resource, pattern="Hopscotch"),
            Block(texture=texture, resource=resource, pattern="Pattern"),
            Block(texture=texture, resource=resource, pattern="Pinwheel"),
            Block(
                texture=texture,
                resource=resource,
                pattern="Small_Bricks",
                balance=-0.5,
                multiplier_strength=0.35,
                height_shading=0.25,
                light_strength=1.0,
            ),
            Block(
                texture=texture,
                resource=resource,
                pattern="Small_Hexagons",
                light=(0.75, 1.0),
                roundness=0.5,
                light_strength=1.25,
                height_shading=0.3,
            ),
            Block(
                texture=texture, resource=resource, pattern="Small_Tiles", roundness=0.6
            ),
            Block(texture=texture, resource=resource, pattern="Stacked_Grid"),
            Block(texture=texture, resource=resource, pattern="Straight_Herringbone"),
            Block(texture=texture, resource=resource, pattern="Tiles"),
            Block(texture=texture, resource=resource, pattern="Windmill"),
        ]

        for block in new_blocks:
            block.light_strength *= strength
            block.light_strength *= 0.6

        blocks.extend(new_blocks)

    return blocks



def get_carpentry_blocks():
    blocks = []

    for texture, resource, strength in [
        ("Blackwood", "Wood_Blackwood_Planks", 1.0),
        ("Darkwood", "Wood_Darkwood_Planks", 1.0),
        ("Deadwood", "Wood_Deadwood_Planks", 1.1),
        ("Drywood", "Wood_Drywood_Planks", 1.2),
        ("Goldenwood", "Wood_Goldenwood_Planks", 0.95),
        ("Greenwood", "Wood_Greenwood_Planks", 1.25),
        ("Hardwood", "Wood_Hardwood_Planks", 1.0),
        ("Lightwood", "Wood_Lightwood_Planks", 1.25),
        ("Redwood", "Wood_Redwood_Planks", 1.0),
        ("Softwood", "Wood_Softwood_Planks", 1.1),
        ("Tropicalwood", "Wood_Tropicalwood_Planks", 1.35),
    ]:
        new_blocks = [
            Block(
                texture=texture,
                resource=resource,
                pattern="Arenberg",
                light=(2.0, 1.0),
                height_shading=0.55,
                roundness=0.75,
            ),
            Block(
                texture=texture,
                resource=resource,
                pattern="Chantilly",
                height_shading=0.35,
                light_strength=0.7,
                roundness=0.75,
            ),
            Block(
                texture=texture,
                resource=resource,
                pattern="Chevron",
                light_strength=1.1,
                height_shading=0.2,
            ),
            Block(
                texture=texture,
                resource=resource,
                pattern="Cube",
                height_shading=0.4,
            ),
            Block(
                texture=texture,
                resource=resource,
                pattern="Double_Herringbone",
                light=(0.1, 1.0),
                roundness=0.75,
                light_strength=1.35,
                height_shading=0.2,
            ),
            Block(
                texture=texture,
                resource=resource,
                pattern="Mosaic",
                light_strength=0.75,
                roundness=0.1,
                height_shading=0.4,
            ),
            Block(
                texture=texture,
                resource=resource,
                pattern="Panel",
                height_shading=0.55,
            ),
            Block(
                texture=texture,
                resource=resource,
                pattern="Parquet",
                light_strength=1.0,
                height_shading=0.1,
                multiplier_strength=0.3,
            ),
            Block(
                texture=texture,
                resource=resource,
                pattern="Strips",
                balance=0.35,
                light_strength=2.25,
                multiplier_strength=0.25,
                height_shading=0.0,
            ),
            Block(
                texture=texture,
                resource=resource,
                pattern="Thin_Herringbone",
                light_strength=0.8,
                roundness=0.5,
                height_shading=0.2,
                multiplier_strength=0.15,
            ),
            Block(
                texture=texture,
                resource=resource,
                pattern="Versailles",
                height_shading=0.4,
                roundness=0.1,
                light_strength=0.6,
                light=(2, 1),
            ),
            Block(
                texture=texture,
                resource=resource,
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



def main(blocks: list[Block], pack: str, material: str, generate_intermediate: bool = False):
    pack_root = Path(__file__).parent.parent.parent / pack / "src/main/resources"
    textures_path = "Common/BlockTextures"
    icons_path = "Common/Icons/ItemsGenerated/Variants"
    files_path = "Server/Item/Items/Variants"
    language_path = "Server/Languages/en-US/variants.lang"

    assets_root = Path(__file__).parent / "assets"

    shutil.rmtree(pack_root / files_path, ignore_errors=True)
    shutil.rmtree(pack_root / icons_path, ignore_errors=True)
    shutil.rmtree(pack_root / textures_path, ignore_errors=True)

    (pack_root / files_path).mkdir(parents=True, exist_ok=True)
    (pack_root / icons_path).mkdir(parents=True, exist_ok=True)
    (pack_root / textures_path).mkdir(parents=True, exist_ok=True)

    if generate_intermediate:
        (assets_root / "intermediate").mkdir(parents=True, exist_ok=True)

    templates = {
        k: (assets_root / f"templates/{k}.json").read_text(encoding="utf-8")
        for k in ("Block", "Half", "Stairs")
    }

    language = read_language_file(pack_root / language_path)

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
        name = f"{block.texture}_{block.pattern}"
        Image.fromarray((image * 255).astype(np.uint8)).save(
            pack_root / textures_path / f"{name}.png"
        )

        # Estimate particle color
        color = median_hex_color(image)

        # Fake icon until proper renderer is available
        Image.fromarray((image * 255).astype(np.uint8)).resize(
            (64, 64), resample=Image.Resampling.NEAREST
        ).save(pack_root / icons_path / f"{name}.png")

        image[:16, 16:, 3] = 0.0
        Image.fromarray((image * 255).astype(np.uint8)).resize(
            (64, 64), resample=Image.Resampling.NEAREST
        ).save(pack_root / icons_path / f"{name}_Stairs.png")

        image[:16, :, 3] = 0.0
        image[8:24, :, :] = image[16:, :, :]
        image[-8:, :, 3] = 0.0
        Image.fromarray((image * 255).astype(np.uint8)).resize(
            (64, 64), resample=Image.Resampling.NEAREST
        ).save(pack_root / icons_path / f"{name}_Half.png")

        # Generate blocks
        for shape, template in templates.items():
            identifier = name if shape == "Block" else f"{name}_{shape}"
            path = pack_root / files_path / f"{identifier}.json"
            path.write_text(
                template.replace("{name}", identifier)
                .replace("{pack}", pack)
                .replace("{parent}", name)
                .replace("{texture}", block.texture)
                .replace("{resource}", block.resource)
                .replace("{pattern}", block.pattern)
                .replace("{color}", color)
                .replace("{material}", material)
            )

        # Generate language entries
        display_name = f"{block.texture.replace("_", " ")} {block.pattern.replace("_", " ")}"
        language[name + ".name"] = f"{display_name}"
        language[name + "_Half.name"] = f"{display_name} Half"
        language[name + "_Stairs.name"] = f"{display_name} Stairs"

    # Save language file
    lang_lines = [f"{key} = {value}" for key, value in language.items()]
    (pack_root / language_path).write_text("\n".join(lang_lines), encoding="utf-8")


if __name__ == "__main__":
    main(get_masonry_blocks(), "YmmersiveMasonry", "Stone")
    main(get_carpentry_blocks(), "YmmersiveCarpentry", "Wood")
    main(get_metalworking_blocks(), "YmmersiveMetalwork", "Metal")
