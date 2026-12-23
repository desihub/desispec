"""
desispec.scripts.refine_bad2dfit
================================

Remove unnecessary BAD2DFIT flags from an existing frame file without re-extracting.
"""

import os
import argparse

import fitsio
import numpy as np
from astropy.io import fits

from desiutil.log import get_logger

from desispec.bad2dfit import get_touches_cosmic, refine_bad2dfit
from desispec.io import read_xytraceset
from desispec.io.util import get_tempfilename
from desispec.maskbits import specmask


def parse(options=None):
    """Parse command line options"""
    parser = argparse.ArgumentParser(
        description="Remove BAD2DFIT flags on bright emission lines and bright continuum from a frame file. "
                    "Only the MASK HDU changes. Sky subtraction and later steps have to be rerun afterwards.")
    parser.add_argument("-i", "--infile", required=True,
                        help="input frame file with a CHI2PIX HDU, before sky subtraction")
    parser.add_argument("--preproc", required=True, help="preproc file that the frame was extracted from")
    parser.add_argument("--psf", required=True, help="PSF file used for the extraction")
    parser.add_argument("-o", "--outfile", required=True, help="output frame file; must not exist")
    return parser.parse_args(options)


def main(args=None):
    """Run the script; args can be a Namespace or a list of command line options"""
    if not isinstance(args, argparse.Namespace):
        args = parse(args)

    log = get_logger()

    #- Never overwrite, so that the original frames can't be lost
    if os.path.exists(args.outfile):
        raise FileExistsError(f'{args.outfile} already exists')

    with fits.open(args.infile, memmap=False) as hdus:
        header = hdus[0].header
        if header['FLAVOR'].strip().lower() != 'science':
            raise ValueError(f"{args.infile} has FLAVOR={header['FLAVOR']}, not science")

        #- Traces are in the observed frame but WAVELENGTH is barycentric corrected
        wave = hdus['WAVELENGTH'].data / header.get('HELIOCOR', 1.0)
        image_mask = fitsio.read(args.preproc, ext='MASK')
        xyset = read_xytraceset(args.psf)

        mask = hdus['MASK'].data.astype(np.uint32)
        if mask.shape[0] != xyset.nspec:
            raise ValueError(f'{mask.shape[0]} spectra in {args.infile} but {xyset.nspec} traces in {args.psf}')

        touches_cosmic = get_touches_cosmic(image_mask, xyset, wave)
        newmask = refine_bad2dfit(mask, hdus['FLUX'].data.astype(float), hdus['IVAR'].data.astype(float),
                                  hdus['CHI2PIX'].data.astype(float), touches_cosmic)

        hdus['MASK'].data = newmask.astype(hdus['MASK'].data.dtype)
        hdus['MASK'].header['B2DREFIN'] = (True, 'BAD2DFIT refined by desi_refine_bad2dfit')
        hdus['MASK'].header['B2DNORIG'] = (int(np.sum((mask & specmask.BAD2DFIT) != 0)), 'Original BAD2DFIT count')
        hdus['MASK'].header['B2DNKEPT'] = (int(np.sum((newmask & specmask.BAD2DFIT) != 0)), 'Refined BAD2DFIT count')

        outdir = os.path.dirname(os.path.abspath(args.outfile))
        os.makedirs(outdir, exist_ok=True)
        tmpfile = get_tempfilename(args.outfile)
        hdus.writeto(tmpfile, overwrite=True, checksum=True)
        os.rename(tmpfile, args.outfile)

    log.info('Wrote %s', args.outfile)
    return 0
