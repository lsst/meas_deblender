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

import lsst.afw.detection as afwDet
import lsst.afw.geom as afwGeom
import lsst.afw.image as afwImage
import lsst.afw.table as afwTable
import lsst.utils.tests
from lsst.meas.deblender import SourceDeblendTask


class MaxNumberOfPeaksTestCase(lsst.utils.tests.TestCase):
    """Test the limit on the number of peaks that are deblended."""

    def setUp(self):
        sigma = 2.0
        stars = ((60, 3e4), (70, 2e4), (81, 1e4))
        self.exposure = afwImage.ExposureF(200, 100)
        self.exposure.setPsf(afwDet.GaussianPsf(25, 25, sigma))
        y, x = np.mgrid[0:100, 0:200]
        for center, flux in stars:
            self.exposure.image.array += (flux/(2*np.pi*sigma**2)
                                          * np.exp(-0.5*((x - center)**2 + (y - 50)**2)/sigma**2))
        self.exposure.image.array += np.random.default_rng(12345).normal(0, 1, y.shape)
        self.exposure.variance.array[:] = 1.0
        self.footprint = afwDet.Footprint(afwGeom.SpanSet.fromShape(35, offset=(70, 50)))
        for center, flux in stars:
            self.footprint.addPeak(center, 50, flux)

    def deblend(self, maxNumberOfPeaks):
        """Deblend the three stars and return the record of the parent."""
        schema = afwTable.SourceTable.makeMinimalSchema()
        config = SourceDeblendTask.ConfigClass()
        config.maxNumberOfPeaks = maxNumberOfPeaks
        task = SourceDeblendTask(schema, config=config)
        sources = afwTable.SourceCatalog(schema)
        sources.addNew().setFootprint(self.footprint)
        task.run(self.exposure, sources)
        parent = sources[0]
        self.assertEqual(len(sources), 1 + parent["deblend_nChild"])
        self.assertEqual(parent["deblend_nPeaks"], 3)
        return parent

    def testNoLimit(self):
        parent = self.deblend(0)
        self.assertEqual(parent["deblend_nChild"], 3)
        self.assertFalse(parent["deblend_tooManyPeaks"])

    def testBelowLimit(self):
        parent = self.deblend(3)
        self.assertEqual(parent["deblend_nChild"], 3)
        self.assertFalse(parent["deblend_tooManyPeaks"])

    def testAboveLimit(self):
        parent = self.deblend(2)
        self.assertEqual(parent["deblend_nChild"], 2)
        self.assertTrue(parent["deblend_tooManyPeaks"])


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    lsst.utils.tests.init()
    unittest.main()
