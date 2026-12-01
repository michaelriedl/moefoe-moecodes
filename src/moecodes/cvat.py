"""Read and write code line polygons in the CVAT for images 1.1 XML format."""

import xml.etree.ElementTree as ET
from pathlib import PurePosixPath

import numpy as np

# A polygon has the 4 corners (4, 2) in frame pixels and the readable flag.
Polygon = tuple[np.ndarray, bool]

LABEL = "code_line"
CORNERS = 4


def read_polygons(xml: str) -> dict[str, list[Polygon]]:
    """Read the `code_line` polygons of each image.

    Args:
        xml: Text of `annotations.xml`.

    Returns:
        The polygons of each image name, with the point order of the file.

    Raises:
        ValueError: If a polygon does not have 4 points.
    """
    polygons: dict[str, list[Polygon]] = {}
    for image in ET.fromstring(xml).iter("image"):
        name = image.get("name", "")
        for element in image.iter("polygon"):
            if element.get("label") != LABEL:
                continue
            points = [
                [float(v) for v in pair.split(",")]
                for pair in element.get("points", "").split(";")
            ]
            if len(points) != CORNERS:
                raise ValueError(
                    f"Polygon of image {name} has {len(points)} points, not {CORNERS}."
                )
            attribute = element.find("attribute[@name='readable']")
            readable = attribute is not None and attribute.text == "true"
            polygons.setdefault(name, []).append((np.array(points), readable))
    return polygons


def write_polygons(polygons: dict[str, list[Polygon]], size: tuple[int, int]) -> str:
    """Write polygons as CVAT XML for import.

    Args:
        polygons: The polygons of each image name.
        size: Image height and width in pixels.

    Returns:
        The XML text.
    """
    height, width = size
    root = ET.Element("annotations")
    ET.SubElement(ET.SubElement(root, "meta"), "task")
    for index, (name, shapes) in enumerate(polygons.items()):
        image = ET.SubElement(
            root,
            "image",
            id=str(index),
            name=PurePosixPath(name).name,
            width=str(width),
            height=str(height),
        )
        for corners, readable in shapes:
            polygon = ET.SubElement(
                image,
                "polygon",
                label=LABEL,
                source="manual",
                occluded="0",
                points=";".join(f"{x:.2f},{y:.2f}" for x, y in corners),
                z_order="0",
            )
            attribute = ET.SubElement(polygon, "attribute", name="readable")
            attribute.text = "true" if readable else "false"
    return ET.tostring(root, encoding="unicode")
