import numpy as np
from scipy import linalg as la
from astropy.io import fits
from astropy import units as u
from radio_beam import Beam
from osvd_sub_multiprocessing import osvd_decomp, osvd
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


# plot data as a 3D cube
cube = data.transpose(1, 2, 0)
# Perform O-SVD decomposition
Ut, St, Vt, U3 = osvd_decomp(cube)

# Extract core singular values from St (diagonal elements across each frequency slice)
# St has shape (nx, ny, nfreq)
nx, ny, nf = St.shape
sjjk = np.zeros((min(nx, ny), nf))
for i in range(nf):
    sjjk[:, i] = np.diag(St[:, :, i])

# Flatten and sort for 1D plot
s_flat = sjjk.flatten()
s_sorted = np.sort(s_flat)[::-1]

# plot 1D singular values
fig, ax = plt.subplots(figsize=(9, 7))
ax.semilogy(s_sorted, marker='o', markersize=2, color='blue', linestyle='None', 
            markerfacecolor='red', markeredgecolor='black', markeredgewidth=0.3)
ax.set_xlabel('O-SVD Mode Index', fontsize=16, fontweight='bold')
ax.set_ylabel('Singular Values', fontsize=16, fontweight='bold')
ax.grid(True, which="both", ls="-", alpha=0.2)
plt.tight_layout()
plt.savefig('msw_cube1_3d_osvd_sigvals_1d.pdf', format='pdf', bbox_inches='tight')
plt.savefig('msw_cube1_3d_osvd_sigvals_1d.png', dpi=300, bbox_inches='tight')
print("Saved 1D O-SVD singular value plots.")
plt.close()

# # plot 1D singular values for each axes
# fig, ax = plt.subplots(figsize=(9, 7))
# ax.semilogy(sjjk[0], marker='o', markersize=2, color='blue', linestyle='None', 
#             markerfacecolor='red', markeredgecolor='black', markeredgewidth=0.3)
# ax.semilogy(sjjk[:, 0], marker='o', markersize=2, color='blue', linestyle='None', 
#             markerfacecolor='green', markeredgecolor='black', markeredgewidth=0.3)
# ax.set_xlabel('O-SVD Mode Index', fontsize=16, fontweight='bold')
# ax.set_ylabel('Singular Values', fontsize=16, fontweight='bold')
# ax.grid(True, which="both", ls="-", alpha=0.2)
# plt.tight_layout()
# plt.savefig('msw_cube1_3d_osvd_sigvals_1d_2axes.pdf', format='pdf', bbox_inches='tight')
# plt.savefig('msw_cube1_3d_osvd_sigvals_1d_2axes.png', dpi=300, bbox_inches='tight')
# print("Saved 1D O-SVD singular value plots.")
# plt.close()

fig, ax = plt.subplots(figsize=(9, 7))
ax.semilogy(sjjk[0], marker='o', markersize=2, color='blue', linestyle='None', 
            markerfacecolor='red', markeredgecolor='black', markeredgewidth=0.3)
ax.set_xlabel('O-SVD Mode Index ($k$)', fontsize=16, fontweight='bold')
ax.set_ylabel('Singular Values', fontsize=16, fontweight='bold')
ax.grid(True, which="both", ls="-", alpha=0.2)
plt.tight_layout()
plt.savefig('msw_cube1_3d_osvd_sigvals_1d_k.pdf', format='pdf', bbox_inches='tight')
plt.savefig('msw_cube1_3d_osvd_sigvals_1d_k.png', dpi=300, bbox_inches='tight')
print("Saved 1D O-SVD singular value plots.")
plt.close()

fig, ax = plt.subplots(figsize=(9, 7))
ax.semilogy(sjjk[:, 0], marker='o', markersize=2, color='blue', linestyle='None', 
            markerfacecolor='red', markeredgecolor='black', markeredgewidth=0.3)
ax.set_xlabel('O-SVD Mode Index ($j$)', fontsize=16, fontweight='bold')
ax.set_ylabel('Singular Values', fontsize=16, fontweight='bold')
ax.grid(True, which="both", ls="-", alpha=0.2)
plt.tight_layout()
plt.savefig('msw_cube1_3d_osvd_sigvals_1d_j.pdf', format='pdf', bbox_inches='tight')
plt.savefig('msw_cube1_3d_osvd_sigvals_1d_j.png', dpi=300, bbox_inches='tight')
print("Saved 1D O-SVD singular value plots.")
plt.close()

fig, ax = plt.subplots(figsize=(9, 7))
ax.semilogy(np.sort(sjjk[0])[::-1], marker='o', markersize=2, color='blue', linestyle='None', 
            markerfacecolor='red', markeredgecolor='black', markeredgewidth=0.3)
ax.set_xlabel('O-SVD Mode Index ($k$)', fontsize=16, fontweight='bold')
ax.set_ylabel('Singular Values', fontsize=16, fontweight='bold')
ax.grid(True, which="both", ls="-", alpha=0.2)
plt.tight_layout()
plt.savefig('msw_cube1_3d_osvd_sigvals_1d_k_sort.pdf', format='pdf', bbox_inches='tight')
plt.savefig('msw_cube1_3d_osvd_sigvals_1d_k_sort.png', dpi=300, bbox_inches='tight')
print("Saved 1D O-SVD singular value plots.")
plt.close()


# # plot sjjk as a 2D image (Core Singular Value Matrix)
# fig, ax = plt.subplots(figsize=(9, 7))
# # Use log scale for 2D visualization to see structure
# im = ax.imshow(np.log10(sjjk), origin='lower', aspect='auto', cmap='plasma') 
# cbar = fig.colorbar(im, ax=ax, pad=0.02)
# cbar.set_label('log10(Singular Value Magnitude)', fontsize=14, fontweight='bold')

# ax.set_xlabel('Frequency Mode Index ($k$)', fontsize=16, fontweight='bold')
# ax.set_ylabel('Angular Mode Index ($j$)', fontsize=16, fontweight='bold')

# plt.tight_layout()
# plt.savefig('msw_cube1_3d_osvd_sigvals_2d.pdf', format='pdf', bbox_inches='tight')
# plt.savefig('msw_cube1_3d_osvd_sigvals_2d.png', dpi=300, bbox_inches='tight')
# print("Saved 2D O-SVD singular value matrix plots.")
# plt.close()


print(len(s_flat[s_flat>=sjjk[5, -1]]))
print(min(sjjk[0, :6]))
print(len(s_flat[s_flat>=min(sjjk[0, :6])]))
print(len(s_flat[s_flat>=min(sjjk[0, :])]))
print(len(s_flat[s_flat>=np.sort(sjjk[0, :])[-100]]))



threshold = np.sort(sjjk[0, :])[-100]

# matrix = data.reshape(len(freq), -1)
# U, s, VT = la.svd(matrix, full_matrices=False)
# threshold = s[100]
print(len(s_flat[s_flat>=threshold]))

# plot sjjk as a 2D image (Core Singular Value Matrix)
fig, ax = plt.subplots(figsize=(9, 7))
# Use log scale for 2D visualization to see structure
im = ax.imshow(np.log10(sjjk), origin='lower', aspect='auto', cmap='plasma') 
cbar = fig.colorbar(im, ax=ax, pad=0.02)
cbar.set_label('log10(Singular Value Magnitude)', fontsize=14, fontweight='bold')

# 在图上添加对应阈值的等高线
ax.contour(np.log10(sjjk), levels=[np.log10(threshold)], colors='k', linewidths=2.5)
# 在图上添加一个横坐标对应 [0, 20] 的绿色矩形框
# from matplotlib.patches import Rectangle
# rect = Rectangle((0, 0), 20, min(nx, ny)-1, linewidth=1.5, edgecolor='green', facecolor='none')
# ax.add_patch(rect)
ax.axvline(20, color='green', linewidth=2.5)

ax.set_xlabel('Frequency Mode Index ($k$)', fontsize=16, fontweight='bold')
ax.set_ylabel('Angular Mode Index ($j$)', fontsize=16, fontweight='bold')

plt.tight_layout()
plt.savefig('msw_cube1_3d_osvd_sigvals_2d.pdf', format='pdf', bbox_inches='tight')
plt.savefig('msw_cube1_3d_osvd_sigvals_2d.png', dpi=300, bbox_inches='tight')
print("Saved 2D O-SVD singular value matrix plots.")
plt.close()


# plot several modes as cube for check
X, Y, Z = np.meshgrid(np.arange(nx), np.arange(ny), -np.arange(nf))

# --------------------------------------------------------------------------------------------
cube_000 = St[0, 0, 0] * Ut[:, 0, 0].reshape(-1, 1, 1) * Vt[0, :, 0].reshape(1, -1, 1) * U3[:, 0].reshape(1, 1, -1)
# plot cube_000
cube = cube_000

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
plt.savefig('cube000_3d.png', dpi=300, bbox_inches='tight')
# plt.savefig('cube000_3d.pdf', dpi=300, bbox_inches='tight')
plt.close()


fig, ax = plt.subplots(figsize=(8, 6))
cslice = cube[:, :, nf//2]
std = np.std(cslice)
im = ax.imshow(cslice, origin='lower', aspect='auto', extent=[ra[0], ra[-1], dec[0], dec[-1]], vmin=-std, vmax=std, cmap='plasma')
cbar = fig.colorbar(im, ax=ax, pad=0.02)
cbar.set_label('Brightness temperature [K]', fontsize=14, fontweight='bold')
ax.set_xlabel('RA [degree]', fontsize=16, fontweight='bold')
ax.set_ylabel('DEC [degree]', fontsize=16, fontweight='bold')

# Adjust layout
plt.tight_layout()

# plt.axis("off")
plt.savefig('cube000_3d_cfreq.png', dpi=300, bbox_inches='tight')
plt.close()
# --------------------------------------------------------------------------------------------


# --------------------------------------------------------------------------------------------
cube_001 = St[0, 0, 1] * Ut[:, 0, 1].reshape(-1, 1, 1) * Vt[0, :, 1].reshape(1, -1, 1) * U3[:, 1].reshape(1, 1, -1)
# plot cube_001
cube = cube_001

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
plt.savefig('cube001_3d.png', dpi=300, bbox_inches='tight')
# plt.savefig('cube001_3d.pdf', dpi=300, bbox_inches='tight')
plt.close()


fig, ax = plt.subplots(figsize=(8, 6))
cslice = cube[:, :, nf//2]
std = np.std(cslice)
im = ax.imshow(cslice, origin='lower', aspect='auto', extent=[ra[0], ra[-1], dec[0], dec[-1]], vmin=-std, vmax=std, cmap='plasma')
cbar = fig.colorbar(im, ax=ax, pad=0.02)
cbar.set_label('Brightness temperature [K]', fontsize=14, fontweight='bold')
ax.set_xlabel('RA [degree]', fontsize=16, fontweight='bold')
ax.set_ylabel('DEC [degree]', fontsize=16, fontweight='bold')

# Adjust layout
plt.tight_layout()

# plt.axis("off")
plt.savefig('cube001_3d_cfreq.png', dpi=300, bbox_inches='tight')
plt.close()
# --------------------------------------------------------------------------------------------



# --------------------------------------------------------------------------------------------
cube_110 = St[1, 1, 0] * Ut[:, 1, 0].reshape(-1, 1, 1) * Vt[1, :, 0].reshape(1, -1, 1) * U3[:, 0].reshape(1, 1, -1)
# plot cube_110
cube = cube_110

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
plt.savefig('cube110_3d.png', dpi=300, bbox_inches='tight')
# plt.savefig('cube110_3d.pdf', dpi=300, bbox_inches='tight')
plt.close()


fig, ax = plt.subplots(figsize=(8, 6))
cslice = cube[:, :, nf//2]
std = np.std(cslice)
im = ax.imshow(cslice, origin='lower', aspect='auto', extent=[ra[0], ra[-1], dec[0], dec[-1]], vmin=-std, vmax=std, cmap='plasma')
cbar = fig.colorbar(im, ax=ax, pad=0.02)
cbar.set_label('Brightness temperature [K]', fontsize=14, fontweight='bold')
ax.set_xlabel('RA [degree]', fontsize=16, fontweight='bold')
ax.set_ylabel('DEC [degree]', fontsize=16, fontweight='bold')

# Adjust layout
plt.tight_layout()

# plt.axis("off")
plt.savefig('cube110_3d_cfreq.png', dpi=300, bbox_inches='tight')
plt.close()
# --------------------------------------------------------------------------------------------





# --------------------------------------------------------------------------------------------
cube_max = St[-1, -1, -1] * Ut[:, -1, -1].reshape(-1, 1, 1) * Vt[-1, :, -1].reshape(1, -1, 1) * U3[:, -1].reshape(1, 1, -1)
# plot cube_max
cube = cube_max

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
plt.savefig('cubemax_3d.png', dpi=300, bbox_inches='tight')
# plt.savefig('cubemax_3d.pdf', dpi=300, bbox_inches='tight')
plt.close()


fig, ax = plt.subplots(figsize=(8, 6))
cslice = cube[:, :, nf//2]
std = np.std(cslice)
im = ax.imshow(cslice, origin='lower', aspect='auto', extent=[ra[0], ra[-1], dec[0], dec[-1]], vmin=-std, vmax=std, cmap='plasma')
cbar = fig.colorbar(im, ax=ax, pad=0.02)
cbar.set_label('Brightness temperature [K]', fontsize=14, fontweight='bold')
ax.set_xlabel('RA [degree]', fontsize=16, fontweight='bold')
ax.set_ylabel('DEC [degree]', fontsize=16, fontweight='bold')

# Adjust layout
plt.tight_layout()

# plt.axis("off")
plt.savefig('cubemax_3d_cfreq.png', dpi=300, bbox_inches='tight')
plt.close()
# --------------------------------------------------------------------------------------------






# compute residual cube and plot
nmode = len(s_flat[s_flat>=threshold])
R = osvd(data, nmode=nmode)

# --------------------------------------------------------------------------------------------
cube = R.transpose(1, 2, 0)

# Academic Colormap and normalization
vmin = cube.min()
vmax = cube.max()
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
plt.savefig('cube_residual_3d.png', dpi=300, bbox_inches='tight')
# plt.savefig('cube_residual_3d.pdf', dpi=300, bbox_inches='tight')
plt.close()


fig, ax = plt.subplots(figsize=(8, 6))
cslice = cube[:, :, nf//2]
std = np.std(cslice)
im = ax.imshow(cslice, origin='lower', aspect='auto', extent=[ra[0], ra[-1], dec[0], dec[-1]], vmin=-std, vmax=std, cmap='plasma')
cbar = fig.colorbar(im, ax=ax, pad=0.02)
cbar.set_label('Brightness temperature [K]', fontsize=14, fontweight='bold')
ax.set_xlabel('RA [degree]', fontsize=16, fontweight='bold')
ax.set_ylabel('DEC [degree]', fontsize=16, fontweight='bold')

# Adjust layout
plt.tight_layout()

# plt.axis("off")
plt.savefig('cube_residual_3d_cfreq.png', dpi=300, bbox_inches='tight')
plt.close()
# --------------------------------------------------------------------------------------------

