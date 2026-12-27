"""
Test desispec.correct_cte
"""

import unittest
from unittest.mock import patch

import numpy as np

from desispec import correct_cte
from desispec.image import Image


class TestCorrectImageViaModel(unittest.TestCase):
    """Test desispec.correct_cte.correct_image_via_model"""

    def setUp(self):
        self.ny, self.nx = 20, 40
        pix = np.full((self.ny, self.nx), 100.0)
        self.image = Image(pix, ivar=np.ones_like(pix), camera='z0',
                           meta=dict(CAMERA='z0'))
        half = self.nx // 2
        self.amps = dict(
            A=np.s_[0:self.ny, 0:half],
            B=np.s_[0:self.ny, half:self.nx])

    def _correct(self, offsets, niter=5):
        """Run the correction with a fake CTE effect.

        offsets[amp] lists the electrons lost by that amp in each iteration.
        Returns the corrected image and the number of iterations.
        """
        amps = {name: self.amps[name] for name in offsets}
        cte = {name: [dict(start=0, stop=self.nx, name=name)]
               for name in offsets}
        ncalls = dict.fromkeys(offsets, 0)

        def transfer_function(entry):
            return entry['name']

        def apply_effects(amp, locations, ctefuns):
            name = ctefuns[0]
            lost = offsets[name][min(ncalls[name], len(offsets[name]) - 1)]
            ncalls[name] += 1
            # alternate the sign by row, so that the rms is `lost`
            sign = np.where(np.arange(amp.shape[0]) % 2 == 0, 1, -1)
            return amp - lost * sign[:, None]

        with patch.object(correct_cte, 'get_cte_params',
                          return_value=(amps, cte)), \
             patch.object(correct_cte, 'get_rowbyrow_image_model',
                          return_value=self.image.pix.copy()) as get_model, \
             patch.object(correct_cte, 'get_transfer_function',
                          side_effect=transfer_function), \
             patch.object(correct_cte, 'apply_multiple_cte_effects',
                          side_effect=apply_effects):
            out = correct_cte.correct_image_via_model(self.image, niter=niter)

        return out, get_model.call_count

    def _rms(self, out, name):
        return np.std((out.pix - self.image.pix)[self.amps[name]])

    def test_all_amps_corrected(self):
        """Every amp is corrected when the first one converges early"""
        out, niter = self._correct(dict(A=[20.0], B=[10.0]))
        self.assertAlmostEqual(self._rms(out, 'A'), 20.0)
        self.assertAlmostEqual(self._rms(out, 'B'), 10.0)
        self.assertEqual(niter, 2)

    def test_same_rms_in_two_amps(self):
        """The rms of one amp is not compared with that of another amp"""
        out, niter = self._correct(dict(A=[20.0, 15.0], B=[20.0, 15.0]))
        self.assertAlmostEqual(self._rms(out, 'A'), 15.0)
        self.assertAlmostEqual(self._rms(out, 'B'), 15.0)
        self.assertEqual(niter, 3)

    def test_iterate_until_last_amp_converges(self):
        """A converged amp does not stop the iterations of the others"""
        out, niter = self._correct(dict(A=[20.0], B=[10.0, 7.0, 5.0]))
        self.assertAlmostEqual(self._rms(out, 'A'), 20.0)
        self.assertAlmostEqual(self._rms(out, 'B'), 5.0)
        self.assertEqual(niter, 4)

    def test_single_amp_stops_when_converged(self):
        """A single amp stops iterating once its correction is stable"""
        out, niter = self._correct(dict(A=[20.0]))
        self.assertAlmostEqual(self._rms(out, 'A'), 20.0)
        self.assertEqual(niter, 2)

    def test_niter_limit(self):
        """niter is respected if the correction does not converge"""
        out, niter = self._correct(dict(A=[20.0, 15.0, 10.0, 5.0]), niter=3)
        self.assertAlmostEqual(self._rms(out, 'A'), 10.0)
        self.assertEqual(niter, 3)
