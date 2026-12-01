import numpy as np
import pytest

from moecodes import cvat

FIVE_POINT_XML = """<annotations><image id="0" name="v_000010.jpg" width="10"
 height="10">
<polygon label="code_line" source="manual" occluded="0"
 points="1,1;2,1;3,2;2,3;1,2" z_order="0"></polygon></image></annotations>"""


def test_polygons_keep_their_point_order_through_xml():
    polygons = {"v_000010.jpg": [(np.array([[9.0, 1], [1, 1], [1, 5], [9, 5]]), True)]}
    back = cvat.read_polygons(cvat.write_polygons(polygons, (720, 1280)))
    np.testing.assert_allclose(
        back["v_000010.jpg"][0][0], polygons["v_000010.jpg"][0][0]
    )
    assert back["v_000010.jpg"][0][1] is True


def test_a_polygon_without_4_points_raises():
    with pytest.raises(ValueError, match="v_000010.jpg"):
        cvat.read_polygons(FIVE_POINT_XML)
