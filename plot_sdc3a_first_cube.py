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

# plot data as a 3D cube
cube = data.transpose(1, 2, 0)
nx, ny, nf = cube.shape
X, Y, Z = np.meshgrid(np.arange(nx), np.arange(ny), -np.arange(nf))

# Academic Colormap and normalization
vmin = 0.01 * cube.min()
vmax = 0.01 * cube.max()
kw = {
    'vmin': vmin,
    'vmax': vmax,
    'levels': np.linspace(vmin, vmax, 150), # Higher levels for smoother gradients
    # 'cmap': "magma",
    'cmap': "plasma",
    'extend': 'both',
}

# Create a high-quality figure for publication
fig = plt.figure(figsize=(8, 7))
ax = fig.add_subplot(111, projection='3d')

# Set better initial view angle
ax.view_init(elev=25, azim=-45)

# Plot contour surfaces with high quality
_ = ax.contourf(X[:, :, 0], Y[:, :, 0], cube[:, :, 1], zdir='z', offset=0, **kw)
_ = ax.contourf(X[0, :, :], cube[0, :, :], Z[0, :, :], zdir='y', offset=0, **kw)
C = ax.contourf(cube[:, -1, :], Y[:, -1, :], Z[:, -1, :], zdir='x', offset=X.max(), **kw)

# Academic-style limits
xmin, xmax = X.min(), X.max()
ymin, ymax = Y.min(), Y.max()
zmin, zmax = Z.min(), Z.max()
ax.set(xlim=[xmin, xmax], ylim=[ymin, ymax], zlim=[zmin, zmax])

# Professional Labels
ax.text((xmin + xmax) / 2, ymin - (ymax - ymin) * 0.15, zmin, "RA", 
        fontsize=16, fontweight='bold', ha='center', va='center')
ax.text(xmax + (xmax - xmin) * 0.15, (ymin + ymax) / 2, zmin, "DEC", 
        fontsize=16, fontweight='bold', ha='center', va='center')
ax.text(xmin - (xmax - xmin) * 0.1, ymin, (zmin + zmax) / 2, "Frequency", 
        fontsize=16, fontweight='bold', ha='center', va='center', rotation=90, zdir=(0, 0, 1))

# Refined Edges
edges_kw = dict(color='black', linewidth=0.8, zorder=1e3, alpha=0.8)
ax.plot([xmin, xmin], [ymin, ymin], [zmin, zmax], **edges_kw)
ax.plot([xmax, xmax], [ymax, ymax], [zmin, zmax], **edges_kw)
ax.plot([xmax, xmax], [ymin, ymin], [zmin, zmax], **edges_kw)
ax.plot([xmin, xmin], [ymin, ymax], [zmax, zmax], **edges_kw)
ax.plot([xmax, xmax], [ymin, ymax], [zmax, zmax], **edges_kw)
ax.plot([xmax, xmax], [ymin, ymax], [zmin, zmin], **edges_kw)
ax.plot([xmin, xmax], [ymin, ymin], [zmin, zmin], **edges_kw)
ax.plot([xmin, xmax], [ymin, ymin], [zmax, zmax], **edges_kw)
ax.plot([xmin, xmax], [ymax, ymax], [zmax, zmax], **edges_kw)

plt.axis("off")
plt.tight_layout()

# Save as vector PDF for publication
plt.savefig('msw_cube1_3d.png', dpi=300, bbox_inches='tight')
# plt.savefig('msw_cube1_3d.pdf', format='pdf', bbox_inches='tight')
plt.close()
