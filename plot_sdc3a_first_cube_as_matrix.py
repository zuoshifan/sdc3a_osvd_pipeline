import numpy as np
from astropy.io import fits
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

# plot data as a flattened 2D matrix
matrix = data.reshape(len(freq), -1)

vmin = 0.01 * matrix.min()
vmax = 0.01 * matrix.max()

fig, ax = plt.subplots(figsize=(12, 6))
im = ax.imshow(matrix, origin='lower', aspect='auto', vmin=vmin, vmax=vmax, cmap='plasma')
cbar = fig.colorbar(im, ax=ax, pad=0.02)
cbar.set_label('Intensity [Jy/beam]', fontsize=14, fontweight='bold')
# ax.set_xlabel('Spatial Pixel', fontsize=16, fontweight='bold')
# ax.set_ylabel('Frequency (Hz)', fontsize=16, fontweight='bold')

# Manually add labels since axis is off
ax.text(0.5, -0.02, 'Spatial Pixel', transform=ax.transAxes, 
        ha='center', va='top', fontsize=16, fontweight='bold')
ax.text(-0.01, 0.5, 'Frequency', transform=ax.transAxes, 
        ha='right', va='center', fontsize=16, fontweight='bold', rotation=90)

# Adjust layout
plt.tight_layout()

plt.axis("off")
plt.savefig('msw_cube1_2d.png', dpi=300, bbox_inches='tight')
plt.close()

