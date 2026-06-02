import numpy as np
import matplotlib.pyplot as plt

# 设置Matplotlib参数以获得高质量输出
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'font.size': 14,
    'axes.titlesize': 16,
    'axes.labelsize': 16,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'legend.fontsize': 14,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'text.usetex': False,
    'figure.autolayout': False
})


kpar = np.loadtxt(f'./bins_kpar.txt')
kper = np.loadtxt(f'./bins_kper.txt')

bands = [(106, 121), (121, 136), (136, 151), (151, 166), (166, 181), (181, 196)]
# 使用第一个波段
bd1, bd2 = bands[0]
ps_band1 = np.loadtxt(f'./OSVD_{bd1}MHz-{bd2}MHz.data')
ps_band1_pca20 = np.loadtxt(f'./PCA20_{bd1}MHz-{bd2}MHz.data')
ps_band1_pca30 = np.loadtxt(f'./PCA30_{bd1}MHz-{bd2}MHz.data')
ps_band1_pca50 = np.loadtxt(f'./PCA50_{bd1}MHz-{bd2}MHz.data')
# ps_band1_pca60 = np.loadtxt(f'./PCA60_{bd1}MHz-{bd2}MHz.data')
# ps_band1_pca100 = np.loadtxt(f'./PCA100_{bd1}MHz-{bd2}MHz.data')


# plot 2d cylindrical power spectra ps_band1 with axes (kper, kpar)
fig, ax = plt.subplots(figsize=(9, 7))

# 使用对数刻度以更好地显示功率谱结构
im = ax.imshow(np.log10(ps_band1), origin='lower', aspect='auto',
               extent=[kper.min(), kper.max(), kpar.min(), kpar.max()],
               # cmap='inferno',  # 使用更适合科学出版的颜色映射
               cmap='plasma',
               interpolation='nearest')  # 保持数据的离散性

# 美化颜色条
cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.046, shrink=0.95)
cbar.set_label(r'$\log_{10}(P(k)) \, [K^2 \, h^{-3} \, \rm{cMpc}^3]$',
               fontsize=16, fontweight='bold')
cbar.ax.tick_params(labelsize=14)

# 设置坐标轴
ax.set_xlabel(r'$k_\perp \, [h \, \rm{cMpc}^{-1}]$', fontsize=18, fontweight='bold')
ax.set_ylabel(r'$k_\parallel \, [h \, \rm{cMpc}^{-1}]$', fontsize=18, fontweight='bold')

# 优化刻度
ax.tick_params(axis='both', which='major', labelsize=14, length=6, width=1.5)
ax.tick_params(axis='both', which='minor', labelsize=12, length=3, width=1)

# 添加轻微的网格以提高可读性
ax.grid(alpha=0.2, linestyle='--', linewidth=0.5)

# 调整布局
plt.tight_layout()

# 保存为多种格式，包括高分辨率PNG和PDF
plt.savefig(f'power_spectrum_{bd1}MHz-{bd2}MHz.png', bbox_inches='tight', dpi=300)
plt.savefig(f'power_spectrum_{bd1}MHz-{bd2}MHz.pdf', format='pdf', bbox_inches='tight')
# plt.savefig(f'power_spectrum_{bd1}MHz-{bd2}MHz.eps', format='eps', bbox_inches='tight')  # EPS格式常用于期刊
plt.close()



kd = np.sqrt(kpar**2 + kper**2)
ps_band1_true = np.loadtxt(f'./sdc3a_data/Truth_revealed/Power_spectra/Truth_106MHz-121MHz.data')

# plot diag of ps_band1 and ps_band1_true
fig, ax = plt.subplots(figsize=(9, 7))

# 使用对数刻度以更好地显示功率谱结构
# ax.plot(kd, np.diag(ps_band1), 'r-', linewidth=2, label='OSVD')
# ax.plot(kd, np.diag(ps_band1_pca20), 'g-', linewidth=2, label='PCA 20')
# ax.plot(kd, np.diag(ps_band1_pca30), 'b-', linewidth=2, label='PCA 30')
# ax.plot(kd, np.diag(ps_band1_pca50), 'c-', linewidth=2, label='PCA 50')
# # ax.plot(kd, np.diag(ps_band1_pca60), 'c-', linewidth=2, label='PCA 60')
# # ax.plot(kd, np.diag(ps_band1_pca100), 'm-', linewidth=2, label='PCA 100')
# ax.plot(kd, np.diag(ps_band1_true), 'ko', linewidth=2, markersize=6, label='Truth')

ax.semilogy(kd, np.diag(ps_band1), 'r-', linewidth=2, label='OSVD')
ax.semilogy(kd, np.diag(ps_band1_pca20), 'g-', linewidth=2, label='PCA 20')
ax.semilogy(kd, np.diag(ps_band1_pca30), 'b-', linewidth=2, label='PCA 30')
ax.semilogy(kd, np.diag(ps_band1_pca50), 'c-', linewidth=2, label='PCA 50')
# ax.semilogy(kd, np.diag(ps_band1_pca60), 'c-', linewidth=2, label='PCA 60')
ax.semilogy(kd, np.diag(ps_band1_true), 'ko', linewidth=2, markersize=6, label='Truth')

# 设置坐标轴
ax.set_xlabel(r'$k \, [h \, \rm{cMpc}^{-1}]$', fontsize=18, fontweight='bold')
ax.set_ylabel(r'$P(k) \, [K^2 \, h^{-3} \, \rm{cMpc}^3]$', fontsize=18, fontweight='bold')

# 优化刻度
ax.tick_params(axis='both', which='major', labelsize=14, length=6, width=1.5)
ax.tick_params(axis='both', which='minor', labelsize=12, length=3, width=1)

# 添加网格
ax.grid(alpha=0.2, linestyle='--', linewidth=0.5)

# 添加图例
ax.legend(fontsize=14, loc='best', frameon=True, framealpha=0.9)

# 调整布局
plt.tight_layout()

# 保存为多种格式
plt.savefig(f'power_spectrum_diag_{bd1}MHz-{bd2}MHz+PCA.png', bbox_inches='tight', dpi=300)
plt.savefig(f'power_spectrum_diag_{bd1}MHz-{bd2}MHz+PCA.pdf', format='pdf', bbox_inches='tight')
# plt.savefig(f'power_spectrum_diag_{bd1}MHz-{bd2}MHz+PCA.eps', format='eps', bbox_inches='tight')
plt.close()