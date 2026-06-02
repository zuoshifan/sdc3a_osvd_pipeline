import numpy as np
from scipy import linalg as la
from astropy.io import fits
from astropy import units as u
from radio_beam import Beam
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import rc

# Academic styling for journal publication
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman"],
    "text.usetex": False,  # Disable LaTeX to fix RuntimeError
    "mathtext.fontset": "stix", # Use STIX fonts which look like Times
    "font.size": 12
})


# read in image data
img_name = './sdc3a_data/data_release_v2/ZW3.msw_image.fits'

hdul = fits.open(img_name)
print(hdul.info())
# print(hdul[0].header)
data = hdul[0].data
print(data.shape, data.dtype)
nfreq, x, y = data.shape

# crop to reserve only central 16 arcsec * 900 / 3600 = 4 deg
N = 900//2
data = data[:, x//2-N:x//2+N, y//2-N:y//2+N]
nfreq, nra, ndec = data.shape
print(nfreq, nra, ndec)

# read in necessary info from header
pix_size = hdul[0].header['CDELT2'] # deg
freq0 = hdul[0].header['CRVAL3']
freq0i = hdul[0].header['CRPIX3']
dfreq = hdul[0].header['CDELT3']
freq = np.linspace(freq0, freq0 + dfreq * (nfreq - freq0i), nfreq) # Hz
print(freq[0]*1.0e-6, freq[-1]*1.0e-6) # Mhz

# frequency bin (6 bins)
freq_bins = np.loadtxt('bins_frequency.txt').astype(int)
nfb = freq_bins.shape[0] # number of frequency bins
fi_bins = (nfreq//nfb) * np.arange(nfb+1)
fi_bins[-1] += 1
datas = [ data[fi_bins[i]:fi_bins[i+1]] for i in range(nfb) ]
freqs = [ freq[fi_bins[i]:fi_bins[i+1]] for i in range(nfb) ]
# print([ freq.shape for freq in freqs ])

# plot the first cube
data = datas[0] # with shape (nfreq, nra, ndec)
freq = freqs[0] # MHz
ra = (np.arange(nra) - nra//2) * pix_size # deg
dec = (np.arange(ndec) - ndec//2) * pix_size # deg

# Convert the image data from Jy/beam to K
# the beam
beam = Beam.from_fits_header(fits.getheader(img_name))
# print(beam)
image_data_K = (data * u.Jy).to(u.K, u.brightness_temperature(freq[:, np.newaxis, np.newaxis]*u.Hz, beam))

data = image_data_K.value


# plot data as a flattened 2D matrix
matrix = data.reshape(len(freq), -1)

U, s, VT = la.svd(matrix, full_matrices=False)


fig, ax = plt.subplots(figsize=(9, 7))
# Corrected marker parameters and styled for publication
ax.semilogy(s, marker='o', markersize=4, color='blue', linestyle='None', markerfacecolor='red', markeredgecolor='black', markeredgewidth=0.5)

ax.set_xlabel('SVD Mode Index', fontsize=16, fontweight='bold')
ax.set_ylabel('Singular Values', fontsize=16, fontweight='bold')

# Add grid for better readability of log scale
ax.grid(True, which="both", ls="-", alpha=0.2)

# Adjust layout
plt.tight_layout()

# Save high-quality plots
plt.savefig('msw_cube1_2d_sigvals.pdf', format='pdf', bbox_inches='tight')
plt.savefig('msw_cube1_2d_sigvals.png', dpi=300, bbox_inches='tight')
print("Saved high-quality SVD singular value plots: msw_cube1_2d_sigvals.pdf/png")
plt.close()

