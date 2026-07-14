# -*- coding: utf-8 -*-
"""
Created on Tue May 12 07:06:33 2026

@author: IMG
"""

# -*- coding: utf-8 -*-
"""
Created on Mon May 11 12:18:38 2026

@author: IMG
"""

# -*- coding: utf-8 -*-
"""
APWP – Projeção de Mollweide
Suporta leitura de polos extras (XLS/XLSX/CSV) para comparação.

Dependências:
    pip install matplotlib numpy pandas adjustText openpyxl
    (cartopy e pmagpy NÃO são necessários nesta versão)

Autor: adaptado por Claude / Iolanda M.
"""

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURAÇÕES — edite somente esta seção
# ═══════════════════════════════════════════════════════════════════════════════

# Arquivo da APWP principal (CSV)
APWP_FILE = r'C:\Users\IMG\Downloads\Path of NEJ APWP_N_hem.csv'

# Arquivo de polos extras para comparação
# Pode ser .csv, .xls ou .xlsx
# Colunas obrigatórias: name, age, A95, plon, plat
# Deixe None para não plotar polos extras
EXTRA_POLES_FILE = r'I:\IMG\Documents\IOLANDA\GEOLOGIA\MESTRADO UNB\APWP\polos_extras.csv'
# EXTRA_POLES_FILE = None  # descomente para desativar

# Colormap da APWP ('plasma_r', 'viridis', 'coolwarm', etc.)
CMAP_NAME = 'plasma_r'

# Faixa do Estateriano (Ma) — mantida apenas para referência; sem diferenciação visual
STATH_MIN, STATH_MAX = 1600, 1800

# Tamanho da figura (largura, altura em polegadas)
FIG_SIZE = (16, 8)

# Caminhos de saída
OUT_SVG = r'I:\IMG\Documents\IOLANDA\GEOLOGIA\MESTRADO UNB\APWP\APWP_Mollweide.svg'
OUT_PDF = r'I:\IMG\Documents\IOLANDA\GEOLOGIA\MESTRADO UNB\APWP\APWP_Mollweide.pdf'

# ═══════════════════════════════════════════════════════════════════════════════
# FUNÇÕES AUXILIARES
# ═══════════════════════════════════════════════════════════════════════════════

def wrap_lon(lon):
    """Converte longitude 0–360 → −180 a +180 (necessário para Mollweide)."""
    return ((np.asarray(lon) + 180) % 360) - 180


def small_circle(clat, clon, r_deg, n=361):
    """
    Gera pontos de um círculo de confiança (A95/P95) de raio r_deg
    em torno do polo (clat, clon).
    Retorna (lats, lons) com longitudes em −180..+180.
    """
    phis   = np.linspace(0, 2 * np.pi, n)
    r      = np.radians(r_deg)
    clat_r = np.radians(clat)
    clon_r = np.radians(clon)
    lats, lons = [], []
    for phi in phis:
        lat = np.arcsin(
            np.sin(clat_r) * np.cos(r) +
            np.cos(clat_r) * np.sin(r) * np.cos(phi)
        )
        dlon = np.arctan2(
            np.sin(phi) * np.sin(r) * np.cos(clat_r),
            np.cos(r) - np.sin(clat_r) * np.sin(lat)
        )
        lats.append(np.degrees(lat))
        lons.append(wrap_lon(np.degrees(clon_r + dlon)))
    return np.array(lats), np.array(lons)


def split_at_wrap(lats, lons, threshold=90):
    """
    Quebra uma linha em segmentos quando ela cruza a borda ±180°
    (evita linhas cruzando o mapa inteiro).
    """
    segs_lat, segs_lon = [[]], [[]]
    for i in range(len(lons)):
        if i > 0 and abs(lons[i] - lons[i - 1]) > threshold:
            segs_lat.append([])
            segs_lon.append([])
        segs_lat[-1].append(lats[i])
        segs_lon[-1].append(lons[i])
    return segs_lat, segs_lon


def great_circle_pts(lat1, lon1, lat2, lon2, n=120):
    """
    Interpola n pontos ao longo do grande círculo entre dois polos.
    Retorna (lats, lons) com longitudes em −180..+180.
    """
    def to_xyz(la, lo):
        la, lo = np.radians(la), np.radians(lo)
        return np.array([np.cos(la) * np.cos(lo),
                         np.cos(la) * np.sin(lo),
                         np.sin(la)])

    v1, v2 = to_xyz(lat1, lon1), to_xyz(lat2, lon2)
    lats, lons = [], []
    for t in np.linspace(0, 1, n):
        v  = v1 * (1 - t) + v2 * t
        nm = np.linalg.norm(v)
        if nm < 1e-12:
            continue
        v /= nm
        lats.append(np.degrees(np.arcsin(np.clip(v[2], -1, 1))))
        lons.append(wrap_lon(np.degrees(np.arctan2(v[1], v[0]))))
    return np.array(lats), np.array(lons)


def plot_line(ax, lats, lons, **kwargs):
    """Plota linha em Mollweide, quebrando no bordo ±180°."""
    for sl, so in zip(*split_at_wrap(lats, lons)):
        if len(sl) < 2:
            continue
        ax.plot(np.radians(so), np.radians(sl), **kwargs)


def plot_fill(ax, lats, lons, **kwargs):
    """Preenche polígono em Mollweide, quebrando no bordo ±180°."""
    for sl, so in zip(*split_at_wrap(lats, lons)):
        if len(sl) < 3:
            continue
        ax.fill(np.radians(so), np.radians(sl), **kwargs)


def load_extra_poles(filepath):
    """
    Lê planilha de polos extras (CSV, XLS ou XLSX).

    Colunas obrigatórias : name, age, A95, plon, plat
    Colunas opcionais    : color, marker
        color  → cor HTML ('#e63946') ou nome matplotlib ('red', 'steelblue'…)
                 Se ausente, usa paleta automática.
        marker → código do símbolo matplotlib ('o', 's', '^', '*', 'D'…)
                 Se ausente, usa 'o'.

    Retorna DataFrame ou None em caso de erro.
    """
    if filepath is None:
        return None
    ext = str(filepath).lower().rsplit('.', 1)[-1]
    try:
        if ext in ('xls', 'xlsx'):
            df = pd.read_excel(filepath)
        else:
            df = pd.read_csv(filepath, sep=';')
        df.columns = df.columns.str.strip()

        # Colunas obrigatórias
        required = {'name', 'age', 'A95', 'plon', 'plat'}
        missing  = required - set(df.columns)
        if missing:
            print(f"[AVISO] Colunas faltando na planilha de polos extras: {missing}")
            return None

        # Paleta automática — usada quando a coluna 'color' está ausente
        # ou quando uma célula está vazia
        _auto_colors = ['#e63946', '#2a9d8f', '#f4a261', '#457b9d',
                        '#8338ec', '#fb5607', '#06d6a0', '#118ab2',
                        '#ff006e', '#ffbe0b', '#3a86ff', '#8ac926']

        # Garante colunas 'color' e 'marker' com fallback
        if 'color' not in df.columns:
            df['color'] = [_auto_colors[i % len(_auto_colors)]
                           for i in range(len(df))]
        else:
            for i, val in enumerate(df['color']):
                if pd.isna(val) or str(val).strip() == '':
                    df.at[df.index[i], 'color'] = _auto_colors[i % len(_auto_colors)]

        if 'marker' not in df.columns:
            df['marker'] = 'o'
        else:
            df['marker'] = df['marker'].fillna('o').replace('', 'o')

        return df
    except Exception as e:
        print(f"[AVISO] Não foi possível carregar polos extras: {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# CARREGAMENTO DOS DADOS
# ═══════════════════════════════════════════════════════════════════════════════

# APWP principal
df = pd.read_csv(APWP_FILE, sep=',')
df.columns = df.columns.str.strip().str.lstrip('\ufeff')
df_u = (df.drop_duplicates(subset=['plat', 'plon', 'age'])
          .sort_values('age', ascending=False)
          .reset_index(drop=True))

ages  = df_u['age'].values
plats = df_u['plat'].values
plons = df_u['plon'].values
p95s  = df_u['P95'].values

# Polos extras (opcional)
df_extra = load_extra_poles(EXTRA_POLES_FILE)

# ═══════════════════════════════════════════════════════════════════════════════
# COLORMAP
# ═══════════════════════════════════════════════════════════════════════════════

cmap = plt.get_cmap(CMAP_NAME)
norm = Normalize(vmin=ages.min(), vmax=ages.max())

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURA
# ═══════════════════════════════════════════════════════════════════════════════

fig = plt.figure(figsize=FIG_SIZE, facecolor='white')
ax  = fig.add_subplot(111, projection='mollweide')
ax.set_facecolor('#dceef8')
ax.grid(True, color='#b8d0e4', linewidth=0.45, linestyle='--', alpha=0.85)

# ── Linha da APWP (grande círculo, segmentos coloridos por idade) ─────────────
for i in range(len(plons) - 1):
    col    = cmap(norm((ages[i] + ages[i + 1]) / 2))
    la_gc, lo_gc = great_circle_pts(plats[i], plons[i],
                                    plats[i + 1], plons[i + 1])
    plot_line(ax, la_gc, lo_gc,
              color=col, lw=2.2, alpha=0.92,
              solid_capstyle='round', zorder=4)

for lbl in ax.get_xticklabels() + ax.get_yticklabels():
    lbl.set_fontsize(7)
    lbl.set_color('#444444')


# ── Ovals de confiança + símbolos + labels da APWP ───────────────────────────
for i in range(len(df_u)):
    col    = cmap(norm(ages[i]))
    plon_w = wrap_lon(plons[i])

    # Oval (A95 / P95) — estilo uniforme para todos os polos
    cy, cx = small_circle(plats[i], plons[i], p95s[i])
    plot_line(ax, cy, cx, color=col, lw=1.0, alpha=0.6, zorder=5)

    # Símbolo do polo — estilo uniforme para todos os polos
    ax.plot(np.radians(plon_w), np.radians(plats[i]),
            marker='o', ms=9, color=col,
            mec='white', mew=0.7, zorder=6)

    # Label de idade — estilo uniforme para todos os polos
    ax.text(np.radians(plon_w),
            np.radians(plats[i]) + 0.07,
            f"{int(round(ages[i]))} Ma",
            fontsize=5.8, fontweight='normal',
            color='#111111',
            ha='center', va='bottom', zorder=8,
            path_effects=[pe.withStroke(linewidth=2.0, foreground='white')])

# ── Polos extras (planilha de comparação) ─────────────────────────────────────
# Cor e símbolo vêm das colunas 'color' e 'marker' da planilha.
# Se ausentes, o código preenche automaticamente (ver load_extra_poles).

legend_extra = []

if df_extra is not None:
    for _, row in df_extra.iterrows():
        ecol   = str(row['color']).strip()
        emrk   = str(row['marker']).strip()
        plon_w = wrap_lon(row['plon'])

        # Tamanho do símbolo: estrela é naturalmente menor visualmente,
        # então compensamos; os demais usam 11 pt
        ems = 20 if emrk == '*' else 11

        # Oval A95
        cy, cx = small_circle(row['plat'], row['plon'], row['A95'])
        plot_line(ax, cy, cx, color=ecol, lw=1.8, alpha=1.0, zorder=9)
        plot_fill(ax, cy, cx, color=ecol, alpha=0.18, zorder=8)

        # Símbolo do polo extra
        ax.plot(np.radians(plon_w), np.radians(row['plat']),
                marker=emrk, ms=ems, color=ecol,
                mec='white', mew=0.8, zorder=10)

        # Label
        ax.text(np.radians(plon_w),
                np.radians(row['plat']) - 0.18,
                f"{row['name']}\n{int(row['age'])} Ma  A95={row['A95']}°",
                fontsize=7.5, color=ecol, fontweight='bold',
                ha='center', va='top', zorder=11,
                path_effects=[pe.withStroke(linewidth=2.2, foreground='white')])

        # Entrada na legenda
        legend_extra.append(
            Line2D([0], [0], marker=emrk, color='w',
                   markerfacecolor=ecol, ms=12 if emrk == '*' else 9,
                   mec='white',
                   label=f"{row['name']} ({int(row['age'])} Ma)")
        )

# ═══════════════════════════════════════════════════════════════════════════════
# COLORBAR
# ═══════════════════════════════════════════════════════════════════════════════

sm = ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax, orientation='vertical',
                    fraction=0.022, pad=0.06, shrink=0.70)
cbar.set_label('Age (Ma)', fontsize=11, labelpad=8)
cbar.ax.invert_yaxis()   # mais antigo no topo
cbar.ax.tick_params(labelsize=9)

# ═══════════════════════════════════════════════════════════════════════════════
# LEGENDA
# ═══════════════════════════════════════════════════════════════════════════════

legend_apwp = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#888888',
           ms=9, mec='white', label='Polo APWP – Cráton SF'),
    mpatches.Patch(edgecolor='#555555', facecolor='none',
                   lw=1, label='Oval de confiança A95/P95'),
]

ax.legend(handles=legend_apwp + legend_extra,
          loc='lower left', fontsize=8.5,
          framealpha=0.93, edgecolor='#aaaaaa',
          bbox_to_anchor=(-0.12, -0.12))

# ═══════════════════════════════════════════════════════════════════════════════
# TÍTULO E SALVAMENTO
# ═══════════════════════════════════════════════════════════════════════════════

ax.set_title(
    'APWP do Cráton São Francisco  |  Projeção de Mollweide',
    fontsize=13, fontweight='bold', pad=18)

plt.tight_layout()

plt.savefig(OUT_SVG, format='svg', bbox_inches='tight', facecolor='white')
plt.savefig(OUT_PDF, format='pdf', bbox_inches='tight', facecolor='white')
print("Figuras salvas com sucesso:")
print(f"  {OUT_SVG}")
print(f"  {OUT_PDF}")

plt.show()