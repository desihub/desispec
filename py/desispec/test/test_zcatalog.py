"""
Test desispec.zcatalog
"""

import os
import tempfile
import unittest
from unittest.mock import patch, call, MagicMock

import numpy as np
import fitsio
from astropy.table import Table, Column

from desispec.io.util import write_bintable
from desispec.zcatalog import (find_primary_spectra, _get_survey_program_from_filename,
                               update_table_columns, _get_column_units,
                               create_summary_catalog)


class TestZCatalog(unittest.TestCase):

    def test_find_primary_spectra(self):
        #- TARGETID ZWARN TSNR2_LRG TEST
        rows = [
           (10, 0, 100.0, 0),
           (10, 0, 200.0, 1),  # larger TSNR2_LRG = better
           (20, 4,   0.0, 1),  # only entry for this target
           (30, 4, 100.0, 0),
           (30, 0,  10.0, 1),  # zwarn=0 trumps larger TSNR2
           (40, 4, 100.0, 1),  # zwarn value doesn't matter except 0 or non-0
           (40, 8,  10.0, 0),
           (50, 8, 100.0, 1),  # zwarn value doesn't matter except 0 or non-0
           (50, 4,  10.0, 0),
           (60, 0,  10.0, 1),  # TSNR2=0 doesn't break things
           (60, 0,   0.0, 0),
           (-1, 0,  10.0, 1),  # negative TARGETIDs are ok
           (-1, 0,   0.0, 0),
        ]

        zcat = Table(rows=rows, names=('TARGETID','ZWARN','TSNR2_LRG','TEST'))
        n, best = find_primary_spectra(zcat)
        self.assertTrue( np.all(zcat['TEST'] == best) )
        self.assertTrue(isinstance(n, np.ndarray))
        self.assertTrue(isinstance(best, np.ndarray))

        # also works for numpy array input
        n, best = find_primary_spectra(np.array(zcat))
        self.assertTrue( np.all(zcat['TEST'] == best) )

        # custom column name
        zcat.rename_column('TSNR2_LRG', 'BLAT')
        n, best = find_primary_spectra(zcat, sort_column='BLAT')
        self.assertTrue( np.all(zcat['TEST'] == best) )

        # custom column name, even if TSNR2_LRG is present don't use it
        zcat['TSNR2_LRG'] = np.zeros(len(zcat))
        n, best = find_primary_spectra(zcat, sort_column='BLAT')
        self.assertTrue( np.all(zcat['TEST'] == best) )

    def test__get_survey_program_from_filename(self):
        survey, program = _get_survey_program_from_filename('/desi/spectro/redux/specprod/zcatalog/v1/zall-main-dark.fits')
        self.assertEqual(survey, 'main')
        self.assertEqual(program, 'dark')
        survey, program = _get_survey_program_from_filename('ztile-sv3-bright-cumulative.fits')
        self.assertEqual(survey, 'sv3')
        self.assertEqual(program, 'bright')

    @patch('desispec.zcatalog.log')
    def test_update_table_columns_default(self, mock_log):
        """Test update_table_columns with columns_list = None.
        """
        rows = 5
        targetid = Column(np.arange(rows, dtype=np.int64), name='TARGETID')
        survey = Column(np.array(['main']*rows), name='SURVEY')
        program = Column(np.array(['dark']*rows), name='PROGRAM')
        desi_target = Column(np.array([0]*rows), name='DESI_TARGET')
        bgs_target = Column(np.array([0]*rows), name='BGS_TARGET')
        numobs_init = Column(np.array([0]*rows), name='NUMOBS_INIT')
        plate_ra = Column(np.array([0]*rows), name='PLATE_RA')
        plate_dec = Column(np.array([0]*rows), name='PLATE_DEC')
        tsnr2_lrg = Column(np.array([0]*rows), name='TSNR2_LRG')
        zcat_nspec = Column(np.array([0]*rows), name='ZCAT_NSPEC')
        zcat_primary = Column(np.array([0]*rows), name='ZCAT_PRIMARY')
        t = Table([targetid, survey, program,
                   numobs_init, plate_ra, plate_dec, desi_target, bgs_target,
                   tsnr2_lrg, zcat_nspec, zcat_primary])
        self.assertListEqual(t.colnames,
                             ['TARGETID', 'SURVEY', 'PROGRAM', 'NUMOBS_INIT',
                              'PLATE_RA', 'PLATE_DEC', 'DESI_TARGET', 'BGS_TARGET',
                              'TSNR2_LRG', 'ZCAT_NSPEC', 'ZCAT_PRIMARY'])
        t2 = update_table_columns(t)
        self.assertListEqual(t2.colnames,
                             ['TARGETID', 'SURVEY', 'PROGRAM', 'NUMOBS_INIT',
                              'PLATE_RA', 'PLATE_DEC', 'TSNR2_LRG', 'ZCAT_NSPEC',
                              'ZCAT_PRIMARY', 'DESI_TARGET', 'BGS_TARGET'])
        mock_log.debug.assert_has_calls([call("columns_list is None"),])

    @patch('desispec.zcatalog.log')
    def test_update_table_columns_user(self, mock_log):
        """Test update_table_columns with columns_list = user-supplied list.
        """
        rows = 5
        targetid = Column(np.arange(rows, dtype=np.int64), name='TARGETID')
        survey = Column(np.array(['main']*rows), name='SURVEY')
        program = Column(np.array(['dark']*rows), name='PROGRAM')
        desi_target = Column(np.array([0]*rows), name='DESI_TARGET')
        bgs_target = Column(np.array([0]*rows), name='BGS_TARGET')
        numobs_init = Column(np.array([0]*rows), name='NUMOBS_INIT')
        plate_ra = Column(np.array([0]*rows), name='PLATE_RA')
        plate_dec = Column(np.array([0]*rows), name='PLATE_DEC')
        tsnr2_lrg = Column(np.array([0]*rows), name='TSNR2_LRG')
        zcat_nspec = Column(np.array([0]*rows), name='ZCAT_NSPEC')
        zcat_primary = Column(np.array([0]*rows), name='ZCAT_PRIMARY')
        t = Table([targetid, survey, program,
                   numobs_init, plate_ra, plate_dec, desi_target, bgs_target,
                   tsnr2_lrg, zcat_nspec, zcat_primary])
        self.assertListEqual(t.colnames,
                             ['TARGETID', 'SURVEY', 'PROGRAM', 'NUMOBS_INIT',
                              'PLATE_RA', 'PLATE_DEC', 'DESI_TARGET', 'BGS_TARGET',
                              'TSNR2_LRG', 'ZCAT_NSPEC', 'ZCAT_PRIMARY'])

        # subset but in standard order
        columns = ['TARGETID', 'SURVEY', 'PROGRAM', 'ZCAT_PRIMARY']
        t2 = update_table_columns(t, columns_list=columns)
        self.assertListEqual(t2.colnames, columns)

        # non-standard order
        columns = ['DESI_TARGET', 'TARGETID', 'PLATE_DEC', 'PLATE_RA']
        t2 = update_table_columns(t, columns_list=columns)
        self.assertListEqual(t2.colnames, columns)

        t2 = update_table_columns(t, columns_list=['TARGETID', 'SURVEY',
                                                   'PROGRAM', 'ZCAT_PRIMARY'])
        self.assertListEqual(t2.colnames,
                             ['TARGETID', 'SURVEY', 'PROGRAM', 'ZCAT_PRIMARY'])
        with self.assertRaises(KeyError):
            t2 = update_table_columns(t, columns_list=['TARGETID', 'SURVEY',
                                                       'PROGRAM', 'FOOBAR'])
        mock_log.debug.assert_has_calls([call("columns_list is user-supplied"),])

    def _write_zcat_inputs(self, indir, survey, program, targetids):
        """Write minimal zpix ZCATALOG, -imaging and -extra input files with units.
        """
        n = len(targetids)
        outdir = os.path.join(indir, survey)
        os.makedirs(outdir, exist_ok=True)
        basefile = os.path.join(outdir, f'zpix-{survey}-{program}')
        header = {'SURVEY': survey, 'PROGRAM': program}

        zcat = Table()
        zcat['TARGETID'] = np.asarray(targetids, dtype=np.int64)
        zcat['TARGET_RA'] = np.linspace(10, 20, n)
        zcat['ZWARN'] = np.zeros(n, dtype=np.int64)
        zcat['EFFTIME_SPEC'] = np.ones(n)
        zcat['ZCAT_NSPEC'] = np.ones(n, dtype=np.int16)
        zcat['ZCAT_PRIMARY'] = np.ones(n, dtype=bool)
        zcat[f'{survey.upper()}_DESI_TARGET'] = np.ones(n, dtype=np.int64)
        write_bintable(basefile+'.fits', zcat, header=header, extname='ZCATALOG',
                       units={'TARGET_RA': 'deg', 'EFFTIME_SPEC': 's'}, clobber=True)

        imaging = Table()
        imaging['TARGETID'] = zcat['TARGETID']
        imaging['FLUX_G'] = np.ones(n, dtype=np.float32)
        imaging['FLUX_IVAR_G'] = np.ones(n, dtype=np.float32)
        write_bintable(basefile+'-imaging.fits', imaging, header=header, extname='ZCATALOG_IMAGING',
                       units={'FLUX_G': 'nanomaggy', 'FLUX_IVAR_G': 'nanomaggy^-2'}, clobber=True)

        extra = Table()
        extra['TARGETID'] = zcat['TARGETID']
        extra['OII_FLUX'] = np.ones(n, dtype=np.float32)
        write_bintable(basefile+'-extra.fits', extra, header=header, extname='ZCATALOG_EXTRA',
                       units={'OII_FLUX': '10**-17 erg/(s cm2)'}, clobber=True)

    def test__get_column_units(self):
        """Test reading column units from a FITS table header.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            self._write_zcat_inputs(tmpdir, 'main', 'dark', [1, 2, 3])
            filename = os.path.join(tmpdir, 'main', 'zpix-main-dark.fits')
            units = _get_column_units(filename, 'ZCATALOG')
            self.assertDictEqual(units, {'TARGET_RA': 'deg', 'EFFTIME_SPEC': 's'})

    def test_create_summary_catalog_units(self):
        """Test that create_summary_catalog propagates column units from the inputs.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            self._write_zcat_inputs(tmpdir, 'main', 'dark', [1, 2, 3])
            self._write_zcat_inputs(tmpdir, 'sv1', 'dark', [2, 4])
            create_summary_catalog('zpix', indir=tmpdir, specprod='test')

            expected = {
                'zall-pix-test.fits': {'TARGET_RA': 'deg', 'EFFTIME_SPEC': 's'},
                'zall-pix-test-imaging.fits': {'FLUX_G': 'nanomaggy', 'FLUX_IVAR_G': 'nanomaggy^-2'},
                'zall-pix-test-extra.fits': {'OII_FLUX': '10**-17 erg/(s cm2)'},
            }
            for basename, expected_units in expected.items():
                filename = os.path.join(tmpdir, 'zall', basename)
                units = _get_column_units(filename, 1)
                self.assertDictEqual(units, expected_units, basename)

            zall = fitsio.read(os.path.join(tmpdir, 'zall', 'zall-pix-test.fits'))
            self.assertEqual(len(zall), 5)
