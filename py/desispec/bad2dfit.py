"""
desispec.bad2dfit
=================

Refine specmask.BAD2DFIT flags so that bright emission lines are not masked.

The extraction sets BAD2DFIT where chi2pix is high compared to the medians over
fibers and over wavelength (see desispec.scripts.extract.get_chi2pix_mask).
Small PSF model errors also produce a high chi2pix at high S/N, so that mask
includes the cores of real emission lines. The functions here only remove flags:
a flagged pixel stays flagged if it touches a CCD pixel masked as a cosmic ray,
or if its chi2pix is high compared to the nearby chi2pix along the same fiber and
to the S/N of any line there.
"""

import numpy as np
from scipy.ndimage import maximum_filter, maximum_filter1d

from desiutil.log import get_logger

from desispec.maskbits import ccdmask, specmask


def get_running_median(spectra, blocksize):
    """
    Return medians in blocks of spectral pixels, interpolated linearly between the block centers

    Args:
        spectra: 2D[nspec, nwave] array
        blocksize (int): number of spectral pixels per block

    Returns:
        2D[nspec, nwave] array of the running median along each spectrum
    """
    nspec, nwave = spectra.shape
    nblock = nwave // blocksize
    if nblock < 1:
        raise ValueError(f'{nwave=} is smaller than {blocksize=}')

    #- any leftover pixels at the end use the value of the last block
    blocks = spectra[:, 0:nblock*blocksize].reshape(nspec, nblock, blocksize)
    medians = np.median(blocks, axis=2)
    centers = np.arange(nblock)*blocksize + (blocksize-1)/2
    pixels = np.arange(nwave)
    return np.array([np.interp(pixels, centers, m) for m in medians])


def get_line_snr(flux, ivar, sky_scale=1.3):
    """
    Return the height of lines above the continuum and the typical sky line, in S/N

    Args:
        flux: 2D[nspec, nwave] extracted flux before sky subtraction
        ivar: 2D[nspec, nwave] inverse variance of flux

    Options:
        sky_scale (float): factor on the typical sky line that is subtracted

    Returns:
        2D[nspec, nwave] array, 0 where there is no line. Each pixel has the
        maximum within +-3 pixels, so that the wings of a line are treated like its peak.

    The typical sky line is a median over spectra, so the input should be a full
    frame. It is subtracted so that a cosmic ray on a sky line is not mistaken for
    a bright line.
    """
    snr = np.clip(flux * np.sqrt(np.clip(ivar, 0, None)), 0, None)
    continuum = get_running_median(snr, 50)

    median_snr = np.median(snr, axis=0)
    sky = np.clip(median_snr - get_running_median(median_snr[None, :], 50)[0], 0, None)

    line = np.clip(snr - continuum - sky_scale*sky, 0, None)
    return maximum_filter1d(line, 7, axis=1)


def get_chi2pix_limit(chi2pix, flux, ivar, scale=5.0, line_coeff=0.02, max_limit=100.0):
    """
    Return the chi2pix above which a spectral pixel is considered a bad fit

    Args:
        chi2pix: 2D[nspec, nwave] array of chi2pix values
        flux: 2D[nspec, nwave] extracted flux before sky subtraction
        ivar: 2D[nspec, nwave] inverse variance of flux

    Options:
        scale (float): factor on the local chi2pix level
        line_coeff (float): coefficient of the squared line S/N
        max_limit (float): upper bound of the limit, so that very bright cosmic rays do not pass as lines

    Returns:
        2D[nspec, nwave] array of chi2pix limits

    The limit is min(max_limit, scale*L + line_coeff*H^2), where L is the running
    median of chi2pix along the fiber in blocks of 200 pixels and H is the line S/N from
    get_line_snr. L follows the PSF model error on the continuum. The blocks are long so
    that CCD defects along the trace do not raise L. The line term increases as (S/N)^2
    because the residuals from a PSF model error are a fixed fraction of the flux.
    The coefficients were chosen empirically.
    """
    level = get_running_median(chi2pix, 200)
    line = get_line_snr(flux, ivar)
    return np.minimum(scale*level + line_coeff*line**2, max_limit)


def get_touches_cosmic(image_mask, xyset, wave, dx=3, dy=2):
    """
    Return which spectral pixels are next to a CCD pixel masked as a cosmic ray

    Args:
        image_mask: 2D CCD mask of desispec.maskbits.ccdmask bits
        xyset: desispec.xytraceset.XYTraceSet with one trace per spectrum
        wave: 1D[nwave] wavelengths in the frame of the traces, i.e. without
            barycentric correction

    Options:
        dx (int): maximum distance in CCD columns
        dy (int): maximum distance in CCD rows

    Returns:
        2D[nspec, nwave] boolean array

    Only ccdmask.COSMIC counts. Saturated pixels occur in the cores of the
    brightest lines, and bad pixels are covered by other specmask bits.
    """
    cosmic = (image_mask & ccdmask.COSMIC) != 0
    near_cosmic = maximum_filter(cosmic, size=(2*dy+1, 2*dx+1))

    ny, nx = image_mask.shape
    touches = np.zeros((xyset.nspec, len(wave)), dtype=bool)
    for i in range(xyset.nspec):
        x = np.clip(np.rint(xyset.x_vs_wave(i, wave)).astype(int), 0, nx-1)
        y = np.clip(np.rint(xyset.y_vs_wave(i, wave)).astype(int), 0, ny-1)
        touches[i] = near_cosmic[y, x]

    return touches


def refine_bad2dfit(mask, flux, ivar, chi2pix, touches_cosmic, ngrow=2):
    """
    Return a copy of a spectral mask with unnecessary BAD2DFIT flags removed

    Args:
        mask: 2D[nspec, nwave] array of specmask bits from the extraction
        flux: 2D[nspec, nwave] extracted flux before sky subtraction
        ivar: 2D[nspec, nwave] inverse variance of flux
        chi2pix: 2D[nspec, nwave] array of chi2pix values
        touches_cosmic: 2D[nspec, nwave] boolean array from get_touches_cosmic

    Options:
        ngrow (int): also keep flags within this many spectral pixels of a pixel
            that is above the chi2pix limit

    Returns:
        2D[nspec, nwave] array of specmask bits. BAD2DFIT is never added, and
        other bits do not change.
    """
    flagged = (mask & specmask.BAD2DFIT) != 0
    isolated = flagged & ~touches_cosmic
    above_limit = isolated & (chi2pix > get_chi2pix_limit(chi2pix, flux, ivar))
    grown = maximum_filter(above_limit, size=(1, 2*ngrow+1), mode='constant', cval=False)
    keep = (flagged & touches_cosmic) | (isolated & grown)

    newmask = mask.copy()
    newmask[flagged & ~keep] ^= specmask.BAD2DFIT

    log = get_logger()
    log.info('Kept %d of %d BAD2DFIT flags', np.sum(keep), np.sum(flagged))
    return newmask
