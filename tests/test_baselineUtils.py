#
# LSST Data Management System
#
# Copyright 2018  AURA/LSST.
#
# This product includes software developed by the
# LSST Project (http://www.lsst.org/).
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the LSST License Statement and
# the GNU General Public License along with this program.  If not,
# see <https://www.lsstcorp.org/LegalNotices/>.
#
import unittest

import numpy as np
from scipy.ndimage import median_filter

import lsst.afw.detection as afwDet
import lsst.afw.geom as afwGeom
import lsst.afw.image as afwImage
import lsst.geom as geom
import lsst.utils.tests
from lsst.meas.deblender import BaselineUtilsF


class BaselineUtilsTestCase(lsst.utils.tests.TestCase):

    def testSignificantEdgePixels(self):
        """Test that all edge pixels above the threshold are returned."""
        image = afwImage.ImageF(geom.Box2I(geom.Point2I(100, 200), geom.Extent2I(20, 10)))
        image.array[:] = 10.0
        box = geom.Box2I(geom.Point2I(105, 203), geom.Extent2I(8, 4))
        footprint = afwDet.Footprint(afwGeom.SpanSet(box))
        # A gap in the lower edge of the box.
        image[geom.Point2I(108, 203)] = 1.0
        expected = {(x, y) for x in range(105, 113) for y in range(203, 207)
                    if x in (105, 112) or y in (203, 206)} - {(108, 203)}

        edge = BaselineUtilsF.getSignificantEdgePixels(image, footprint, 5.0)
        x, y = edge.spans.indices()[::-1]
        self.assertEqual(set(zip(x.tolist(), y.tolist())), expected)

    def testMedianFilter(self):
        """Test the filter inside the margins, which keep the input."""
        image = afwImage.ImageF(23, 17)
        image.array[:] = np.random.default_rng(12345).normal(size=image.array.shape)
        for halfsize in (1, 2, 3):
            with self.subTest(halfsize=halfsize):
                output = afwImage.ImageF(image.getBBox())
                BaselineUtilsF.medianFilter(image, output, halfsize)
                inside = (slice(halfsize, -halfsize), slice(halfsize, -halfsize))
                expected = image.array.copy()
                expected[inside] = median_filter(image.array, size=2*halfsize + 1)[inside]
                self.assertFloatsEqual(output.array, expected)


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    lsst.utils.tests.init()
    unittest.main()
