# -*- coding: utf-8 -*-
"""
Created on Tue Oct  7 10:48:19 2025

@author: IMG
"""

import csv
import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import os
from pathlib import Path
from scipy import signal
from scipy.ndimage import uniform_filter1d

def limpar_caminho(caminho_sujo):
    """Remove caracteres Unicode de formatação direcional dos caminhos de arquivo"""
    caracteres_unicode = ['\u202a', '\u202c', '\u202d', '\u202e', '\u200e', '\u200f']
    caminho_limpo = caminho_sujo
    for char in caracteres_unicode:
        caminho_limpo = caminho_limpo.replace(char, '')
    return caminho_limpo.strip()

def detectar_codificacao(arquivo):
    """Detecta a codificação do arquivo tentando várias opções"""
    codificacoes = ['utf-8', 'latin-1', 'windows-1252', 'iso-8859-1', 'cp1252']
    
    for codificacao in codificacoes:
        try:
            with open(arquivo, 'r', encoding=codificacao) as f:
                f.read()
            print(f"Detected encoding: {codificacao}")
            return codificacao
        except UnicodeDecodeError:
            continue
    
    print("Could not detect encoding. Using 'latin-1' as default.")
    return 'latin-1'

def extrair_dados_entre_linhas(arquivo_entrada, arquivo_saida, linha_inicial, linha_final):
    # Limpar caminhos antes de usar
    arquivo_entrada_limpo = limpar_caminho(arquivo_entrada)
    arquivo_saida_limpo = limpar_caminho(arquivo_saida)
    
    codificacao = detectar_codificacao(arquivo_entrada_limpo)
    
    with open(arquivo_entrada_limpo, 'r', encoding=codificacao) as arquivo:
        leitor_csv = csv.reader(arquivo)
        dados = list(leitor_csv)
        
    dados_extras = dados[linha_inicial-1:linha_final]  # Indices das linhas começam em 0
    
    with open(arquivo_saida_limpo, 'w', newline='', encoding='utf-8') as arquivo:
        escritor_csv = csv.writer(arquivo)
        escritor_csv.writerows(dados_extras)

def extrair_valor_palavra_chave(arquivo_txt, palavra_chave):
    arquivo_limpo = limpar_caminho(arquivo_txt)
    codificacao = detectar_codificacao(arquivo_limpo)
    
    with open(arquivo_limpo, 'r', encoding=codificacao) as file:
        for line in file:
            if palavra_chave in line:
                match = re.search(r"[-+]?\d*\.\d+E[-+]?\d+|\d+E[-+]?\d+", line)
                if match:
                    valor = match.group()
                    valor = valor.replace('+', '')  # Remover sinal positivo desnecessário
                    return valor
    return None

def detectar_unidade_campo(valor_max_campo):
    """Detecta automaticamente a unidade do campo magnético baseada na magnitude"""
    # CORREÇÃO: Garantir que valor_max_campo seja numérico
    try:
        # Se for string, tentar converter para float
        if isinstance(valor_max_campo, str):
            valor_max_campo = float(valor_max_campo)
        
        # Se for pandas Series ou numpy array, pegar o valor máximo
        if hasattr(valor_max_campo, 'max'):
            valor_max_campo = valor_max_campo.max()
            
        # Agora aplicar abs() em valor numérico
        valor_abs = abs(float(valor_max_campo))
        
    except (ValueError, TypeError) as e:
        print(f"Error processing valor_max_campo: {e}")
        return 'T'  # Padrão para Tesla
    
    # CORREÇÃO: Ajustar limites para campo magnético aplicado de 1T máximo
    if valor_abs > 50000:  # Provavelmente em Oersted (1T = ~10000 Oe)
        return 'Oe'
    elif valor_abs > 5000:   # Provavelmente em miliTesla (1T = 1000 mT)
        return 'mT'
    elif valor_abs > 50:    # Provavelmente em kiloOersted
        return 'kOe'
    else:  # Provavelmente em Tesla (esperado: ~1T)
        return 'T'

def converter_para_tesla(valor, unidade_origem):
    """Converte valor para Tesla"""
    fatores_conversao = {
        'T': 1,
        'mT': 1e-3,
        'Oe': 1e-4,
        'kOe': 1e-1
    }
    return valor * fatores_conversao.get(unidade_origem, 1)

def converter_string_para_float(valor_string):
    """Converte string em notação científica para float"""
    if valor_string is None:
        return None
    try:
        # Limpar a string e converter
        valor_limpo = valor_string.replace('E', 'e').replace('+', '')
        return float(valor_limpo)
    except (ValueError, AttributeError, TypeError) as e:
        print(f"Error converting '{valor_string}' to float: {e}")
        return None

def formatar_valor_cientifico(valor, algarismos_significativos=6, forcar_notacao_cientifica=False):
    """
    Formata um valor com notação científica e máximo de algarismos significativos
    """
    if valor is None or valor == 0:
        return "N/A"
    
    try:
        # Converte para float se necessário
        if isinstance(valor, str):
            valor = float(valor)
        
        valor_abs = abs(valor)
        
        # Se forçar notação científica ou valor muito pequeno/grande, usar sempre E
        if forcar_notacao_cientifica or valor_abs < 1e-3 or valor_abs > 1000:
            formato = f"{{:.{algarismos_significativos-1}E}}"
            return formato.format(valor)
        else:
            # Para valores "normais", usar formato decimal com máximos algarismos
            if valor_abs >= 1:
                casas_decimais = max(0, algarismos_significativos - len(str(int(valor_abs))))
            else:
                # Contar zeros após o ponto decimal
                zeros_apos_decimal = -int(np.floor(np.log10(valor_abs))) - 1
                casas_decimais = zeros_apos_decimal + algarismos_significativos
            
            formato = f"{{:.{casas_decimais}f}}"
            return formato.format(valor)
            
    except (ValueError, TypeError, OverflowError):
        return str(valor)

def aplicar_suavizacao(magnetizacao, intensidade, metodo='savgol'):
    """
    Aplica suavização com parâmetros pré-definidos
    """
    from scipy.ndimage import gaussian_filter1d
    
    if metodo == 'savgol':
        if intensidade == 'baixa':
            janela, ordem = 7, 2
        elif intensidade == 'media':
            janela, ordem = 15, 3
        else:  # forte
            janela, ordem = 25, 3
        
        # Garantir que janela não seja maior que os dados
        janela = min(janela, len(magnetizacao)-1)
        if janela % 2 == 0:
            janela -= 1
            
        return signal.savgol_filter(magnetizacao, janela, ordem)
    
    elif metodo == 'gaussian':
        if intensidade == 'baixa':
            sigma = 1.0
        elif intensidade == 'media':
            sigma = 2.5
        else:  # forte
            sigma = 5.0
            
        return gaussian_filter1d(magnetizacao, sigma=sigma)
    
    elif metodo == 'moving':
        if intensidade == 'baixa':
            janela = 5
        elif intensidade == 'media':
            janela = 11
        else:  # forte
            janela = 21
            
        return uniform_filter1d(magnetizacao, size=janela, mode='nearest')

def mostrar_opcoes_suavizacao(campo_magnetico, magnetizacao, titulo=""):
    """
    Mostra opções de suavização em uma figura interativa
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'Smoothing Options - {titulo}', fontsize=14, fontweight='bold')
    
    # Dados originais
    axes[0,0].plot(campo_magnetico, magnetizacao, 'b-', linewidth=0.8, label='Original')
    axes[0,0].set_title('Original (No Smoothing)')
    axes[0,0].grid(True, alpha=0.3)
    axes[0,0].axhline(0, color='black', linestyle='-', linewidth=0.5)
    axes[0,0].axvline(0, color='black', linestyle='-', linewidth=0.5)
    
    # Suavização baixa
    mag_baixa = aplicar_suavizacao(magnetizacao, 'baixa', 'savgol')
    axes[0,1].plot(campo_magnetico, mag_baixa, 'g-', linewidth=0.8, label='Low')
    axes[0,1].set_title('LOW Smoothing (Savgol 7pts)')
    axes[0,1].grid(True, alpha=0.3)
    axes[0,1].axhline(0, color='black', linestyle='-', linewidth=0.5)
    axes[0,1].axvline(0, color='black', linestyle='-', linewidth=0.5)
    
    # Suavização média
    mag_media = aplicar_suavizacao(magnetizacao, 'media', 'savgol')
    axes[1,0].plot(campo_magnetico, mag_media, 'orange', linewidth=0.8, label='Medium')
    axes[1,0].set_title('MEDIUM Smoothing (Savgol 15pts)')
    axes[1,0].grid(True, alpha=0.3)
    axes[1,0].axhline(0, color='black', linestyle='-', linewidth=0.5)
    axes[1,0].axvline(0, color='black', linestyle='-', linewidth=0.5)
    
    # Suavização forte
    mag_forte = aplicar_suavizacao(magnetizacao, 'forte', 'savgol')
    axes[1,1].plot(campo_magnetico, mag_forte, 'r-', linewidth=0.8, label='Strong')
    axes[1,1].set_title('STRONG Smoothing (Savgol 25pts)')
    axes[1,1].grid(True, alpha=0.3)
    axes[1,1].axhline(0, color='black', linestyle='-', linewidth=0.5)
    axes[1,1].axvline(0, color='black', linestyle='-', linewidth=0.5)
    
    # Configurar todos os subplots
    for ax in axes.flat:
        ax.set_xlabel('Magnetic Field (T)', fontsize=10)
        ax.set_ylabel('Magnetic Moment (Am²)', fontsize=10)
        ax.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
    
    plt.tight_layout()
    plt.show()
    
    return mag_baixa, mag_media, mag_forte

def suavizar_dados_interativo(campo_magnetico, magnetizacao, label=""):
    """
    Função simplificada para suavização de dados
    """
    print(f"\n=== DATA SMOOTHING {label} ===")
    print("Apply smoothing to data? (y/n): ", end="")
    resposta = input().lower().strip()
    
    if resposta not in ['s', 'sim', 'y', 'yes']:
        print("Smoothing not applied.")
        return campo_magnetico, magnetizacao
    
    print("\nSmoothing options:")
    print("1. LOW smoothing (preserves details)")
    print("2. MEDIUM smoothing (balanced)")
    print("3. STRONG smoothing (removes more noise)")
    print("4. View visual comparison and choose")
    print("5. Custom (choose method)")
    
    while True:
        try:
            opcao = int(input("Choose an option (1-5): "))
            if opcao in [1, 2, 3, 4, 5]:
                break
            else:
                print("Invalid option. Choose between 1-5.")
        except ValueError:
            print("Please enter a valid number.")
    
    if opcao == 1:  # Baixa
        magnetizacao_suavizada = aplicar_suavizacao(magnetizacao, 'baixa', 'savgol')
        print("Applied LOW smoothing (Savitzky-Golay, 7 points)")
        
    elif opcao == 2:  # Média
        magnetizacao_suavizada = aplicar_suavizacao(magnetizacao, 'media', 'savgol')
        print("Applied MEDIUM smoothing (Savitzky-Golay, 15 points)")
        
    elif opcao == 3:  # Forte
        magnetizacao_suavizada = aplicar_suavizacao(magnetizacao, 'forte', 'savgol')
        print("Applied STRONG smoothing (Savitzky-Golay, 25 points)")
        
    elif opcao == 4:  # Comparação visual
        print("Showing smoothing options...")
        mag_baixa, mag_media, mag_forte = mostrar_opcoes_suavizacao(campo_magnetico, magnetizacao, label)
        
        while True:
            try:
                escolha = int(input("\nWhich option do you want to use? (0=Original, 1=Low, 2=Medium, 3=Strong): "))
                if escolha == 0:
                    magnetizacao_suavizada = magnetizacao
                    print("Kept original data.")
                elif escolha == 1:
                    magnetizacao_suavizada = mag_baixa
                    print("Applied LOW smoothing.")
                elif escolha == 2:
                    magnetizacao_suavizada = mag_media
                    print("Applied MEDIUM smoothing.")
                elif escolha == 3:
                    magnetizacao_suavizada = mag_forte
                    print("Applied STRONG smoothing.")
                else:
                    print("Invalid option. Choose between 0-3.")
                    continue
                break
            except ValueError:
                print("Please enter a valid number.")
                
    elif opcao == 5:  # Personalizada
        print("\nAvailable methods:")
        print("1. Savitzky-Golay (recommended)")
        print("2. Gaussian")
        print("3. Moving average")
        
        while True:
            try:
                metodo_num = int(input("Choose method (1-3): "))
                if metodo_num == 1:
                    metodo = 'savgol'
                elif metodo_num == 2:
                    metodo = 'gaussian'
                elif metodo_num == 3:
                    metodo = 'moving'
                else:
                    print("Invalid option.")
                    continue
                break
            except ValueError:
                print("Please enter a valid number.")
        
        print("\nIntensities:")
        print("1. Low")
        print("2. Medium") 
        print("3. Strong")
        
        while True:
            try:
                intens_num = int(input("Choose intensity (1-3): "))
                if intens_num == 1:
                    intensidade = 'baixa'
                elif intens_num == 2:
                    intensidade = 'media'
                elif intens_num == 3:
                    intensidade = 'forte'
                else:
                    print("Invalid option.")
                    continue
                break
            except ValueError:
                print("Please enter a valid number.")
        
        magnetizacao_suavizada = aplicar_suavizacao(magnetizacao, intensidade, metodo)
        print(f"Applied {intensidade.upper()} smoothing with {metodo} method.")
    
    return campo_magnetico, magnetizacao_suavizada

# Definir caminhos dos arquivos (aplicando limpeza)
arquivo_entrada = limpar_caminho(r'‪C:\Users\IMG\Desktop\IOLANDA_USPMAG_FINAL\DADOS FINAIS USPMAG_TODOS\Iolanda_VSM\TDAS MEDIDAS\RAR_03_HYS')
arquivo_saida = limpar_caminho(r'‪C:\Users\IMG\Desktop\IOLANDA_USPMAG_FINAL\DADOS FINAIS USPMAG_TODOS\Iolanda_VSM\TDAS MEDIDAS\RAR_03_HYS_Plot')

# Extrair dados entre as linhas especificadas
print("Extracting data between lines...")
extrair_dados_entre_linhas(arquivo_entrada, arquivo_saida, 87, 2089)

# Arquivo com valores de Saturação, Remanência e Coercividade
arquivo_valores = limpar_caminho(r'‪C:\Users\IMG\Desktop\IOLANDA_USPMAG_FINAL\DADOS FINAIS USPMAG_TODOS\Iolanda_VSM\TDAS MEDIDAS\RAR_03_HYS')

# Extrair valores dos parâmetros magnéticos
print("Extracting magnetic parameters...")
Ms = extrair_valor_palavra_chave(arquivo_valores, "Saturation")
Mrs = extrair_valor_palavra_chave(arquivo_valores, "Remanence")
Hc = extrair_valor_palavra_chave(arquivo_valores, "Coercivity")

# Arquivo contendo o valor de Coercividade Remanente
arquivo_coercivity_remanent = limpar_caminho(r'‪C:\Users\IMG\Desktop\IOLANDA_USPMAG_FINAL\DADOS FINAIS USPMAG_TODOS\Iolanda_VSM\TDAS MEDIDAS\RAR_03_BF')
Hcr = extrair_valor_palavra_chave(arquivo_coercivity_remanent, "Coercivity (remanent)")

print(f"Extracted parameters:")
print(f"Ms (Saturation): {Ms}")
print(f"Mrs (Remanence): {Mrs}")
print(f"Hc (Coercivity): {Hc}")
print(f"Hcr (Remanent Coercivity): {Hcr}")

# Carregar dados do arquivo CSV
arquivo_csv = limpar_caminho(r'‪C:\Users\IMG\Desktop\IOLANDA_USPMAG_FINAL\DADOS FINAIS USPMAG_TODOS\Iolanda_VSM\TDAS MEDIDAS\RAR_03_HYS_Plot')

try:
    df = pd.read_csv(arquivo_csv, header=None)
    print(f"CSV file loaded successfully. Dimensions: {df.shape}")
except Exception as e:
    print(f"Error loading CSV: {e}")
    # Tentar com diferentes codificações
    for encoding in ['utf-8', 'latin-1', 'windows-1252']:
        try:
            df = pd.read_csv(arquivo_csv, header=None, encoding=encoding)
            print(f"CSV loaded with encoding {encoding}")
            break
        except:
            continue

# Extrair colunas de campo magnético e magnetização
campo_magnetico = df.iloc[:, 0]  
magnetizacao_sem_correcao = df.iloc[:, 1] if len(df.columns) > 1 else None  
campo_corrigido = df.iloc[:, 2] if len(df.columns) > 2 else None  
magnetizacao_corrigida = df.iloc[:, 3] if len(df.columns) > 3 else None  

# CORREÇÃO DAS UNIDADES DO CAMPO MAGNÉTICO - A/m para Tesla
# Garantir que os dados sejam numéricos antes de processar
try:
    campo_magnetico = pd.to_numeric(campo_magnetico, errors='coerce')
    if campo_corrigido is not None:
        campo_corrigido = pd.to_numeric(campo_corrigido, errors='coerce')
    if magnetizacao_sem_correcao is not None:
        magnetizacao_sem_correcao = pd.to_numeric(magnetizacao_sem_correcao, errors='coerce')
    if magnetizacao_corrigida is not None:
        magnetizacao_corrigida = pd.to_numeric(magnetizacao_corrigida, errors='coerce')
except Exception as e:
    print(f"Error converting data to numeric: {e}")

valor_max_campo = campo_magnetico.abs().max()
print(f"Maximum RAW field value: {valor_max_campo}")

# CORREÇÃO: Dados estão em A/m, converter para Tesla
# 1 Tesla = 795774.7 A/m (no vácuo, μ₀ = 4π × 10⁻⁷ H/m)
# Conversão: B(T) = μ₀ × H(A/m)
mu_0 = 4 * 3.14159265359 * 1e-7  # Permeabilidade magnética do vácuo

if valor_max_campo > 1000:  # Valores altos indicam A/m
    unidade_detectada = 'A/m'
    campo_magnetico_tesla = campo_magnetico * mu_0  # A/m para Tesla
    if campo_corrigido is not None:
        campo_corrigido_tesla = campo_corrigido * mu_0
    else:
        campo_corrigido_tesla = None
    print(f"CORRECTION: Converting from A/m to Tesla (μ₀ = {mu_0:.2e})")
else:  # Já em Tesla
    unidade_detectada = 'T'
    campo_magnetico_tesla = campo_magnetico
    campo_corrigido_tesla = campo_corrigido
    print(f"CORRECTION: Data already in Tesla")

print(f"Detected unit: {unidade_detectada}")
print(f"Corrected field range: {campo_magnetico_tesla.min():.4f} to {campo_magnetico_tesla.max():.4f} T")

# CORREÇÃO: Usar função auxiliar para converter strings para float
hc_valor = converter_string_para_float(Hc)
hcr_valor = converter_string_para_float(Hcr)

print(f"\nDEBUG - Converted values:")
print(f"hc_valor: {hc_valor}")
print(f"hcr_valor: {hcr_valor}")

# Converter valores de Hc e Hcr para Tesla
hc_tesla = None
hcr_tesla = None

# CORREÇÃO para Hc e Hcr - converter A/m para Tesla
if hc_valor is not None:
    # Coercividade também está em A/m, converter para Tesla
    if unidade_detectada == 'A/m':
        hc_tesla = hc_valor * mu_0  # A/m para Tesla
        print(f"DEBUG - Hc converted from A/m to Tesla: {hc_tesla:.6E} T")
    else:
        hc_tesla = hc_valor
        print(f"DEBUG - Hc already in Tesla: {hc_tesla}")

if hcr_valor is not None:
    # Verificar se Hcr está com valor muito baixo (possível erro na extração)
    print(f"DEBUG - Raw Hcr value: {hcr_valor}")
    if abs(hcr_valor) < 1e-3:  # Valor muito baixo, possível erro
        print("WARNING: Hcr value too low, possible extraction error")
        hcr_tesla = None  # Marcar como inválido
    else:
        if unidade_detectada == 'A/m':
            hcr_tesla = hcr_valor * mu_0  # A/m para Tesla
            print(f"DEBUG - Hcr converted from A/m to Tesla: {hcr_tesla:.6E} T")
        else:
            hcr_tesla = hcr_valor
            print(f"DEBUG - Hcr already in Tesla: {hcr_tesla}")
else:
    hcr_tesla = None

print(f"DEBUG - Final values:")
print(f"hc_tesla: {hc_tesla}")
print(f"hcr_tesla: {hcr_tesla}")

# SUAVIZAÇÃO INTERATIVA DOS DADOS
# Aplicar suavização nos dados se solicitado pelo usuário
campo_plot_sem_correcao = campo_magnetico_tesla.copy()
magnetizacao_plot_sem_correcao = magnetizacao_sem_correcao.copy() if magnetizacao_sem_correcao is not None else None

campo_plot_corrigida = campo_corrigido_tesla.copy() if campo_corrigido_tesla is not None else None
magnetizacao_plot_corrigida = magnetizacao_corrigida.copy() if magnetizacao_corrigida is not None else None

# Suavização para dados sem correção
if magnetizacao_plot_sem_correcao is not None:
    campo_plot_sem_correcao, magnetizacao_plot_sem_correcao = suavizar_dados_interativo(
        campo_plot_sem_correcao, magnetizacao_plot_sem_correcao, "(UNCORRECTED)"
    )

# Suavização para dados corrigidos
if campo_plot_corrigida is not None and magnetizacao_plot_corrigida is not None:
    campo_plot_corrigida, magnetizacao_plot_corrigida = suavizar_dados_interativo(
        campo_plot_corrigida, magnetizacao_plot_corrigida, "(CORRECTED)"
    )

# Criar a figura com fonte tamanho 24
plt.rcParams.update({'font.size': 24})
plt.figure(figsize=(16, 10))

# Curva sem correção
if magnetizacao_plot_sem_correcao is not None:
    plt.plot(campo_plot_sem_correcao, magnetizacao_plot_sem_correcao, 
             label='Uncorrected', linestyle='-', color='red', linewidth=0.8)

# Curva corrigida
if campo_plot_corrigida is not None and magnetizacao_plot_corrigida is not None:
    plt.plot(campo_plot_corrigida, magnetizacao_plot_corrigida, 
             label='Corrected', linestyle='-', color='blue', linewidth=0.8)

# Configurar a formatação dos valores no eixo y em notação científica
plt.ticklabel_format(style='sci', axis='y', scilimits=(0,0))

# Remover ticks dos eixos superior e direito
plt.tick_params(axis='x', top=False, labelsize=24)
plt.tick_params(axis='y', right=False, labelsize=24)

# Adicionar linhas centrais nos eixos
plt.axhline(0, color='black', linestyle='-', linewidth=0.5)  
plt.axvline(0, color='black', linestyle='-', linewidth=0.5)  

# Adicionar os valores extraídos no gráfico
texto_y = 0.85  # Posição inicial no eixo y
if Ms is not None:
    plt.text(0.02, texto_y, f'Ms = {Ms} Am²', transform=plt.gca().transAxes, fontsize=24)
    texto_y -= 0.05

if Mrs is not None:
    plt.text(0.02, texto_y, f'Mrs = {Mrs} Am²', transform=plt.gca().transAxes, fontsize=24)
    texto_y -= 0.05

if hc_tesla is not None:
    hc_formatado = formatar_valor_cientifico(hc_tesla, 6, forcar_notacao_cientifica=True)
    plt.text(0.02, texto_y, f'Hc = {hc_formatado} T', transform=plt.gca().transAxes, fontsize=24)
    texto_y -= 0.05

if hcr_tesla is not None:
    hcr_formatado = formatar_valor_cientifico(hcr_tesla, 6, forcar_notacao_cientifica=True)
    plt.text(0.02, texto_y, f'Hcr = {hcr_formatado} T', transform=plt.gca().transAxes, fontsize=24)

# Calcular razões importantes para classificação mineralógica
if Ms and Mrs and hc_tesla is not None:
    try:
        ms_val = converter_string_para_float(Ms)
        mrs_val = converter_string_para_float(Mrs)
        
        if ms_val is not None and mrs_val is not None:
            print(f"DEBUG - Values for calculation:")
            print(f"ms_val: {ms_val}")
            print(f"mrs_val: {mrs_val}")
            print(f"hc_tesla: {hc_tesla}")
            print(f"hcr_tesla: {hcr_tesla}")
            
            mrs_ms_ratio = mrs_val / ms_val if ms_val != 0 else 0
            
            # Verificar se Hcr está disponível para calcular razão
            if hcr_tesla is not None and hc_tesla != 0:
                hcr_hc_ratio = hcr_tesla / hc_tesla
            else:
                hcr_hc_ratio = None
                print("WARNING: Hcr/Hc ratio cannot be calculated (invalid or unavailable Hcr)")
            
            print(f"DEBUG - Calculated ratios:")
            print(f"Mrs/Ms: {mrs_ms_ratio}")
            print(f"Hcr/Hc: {hcr_hc_ratio if hcr_hc_ratio is not None else 'N/A'}")
            
            # Razões no gráfico com formatação melhorada e máxima precisão
            mrs_ms_formatado = formatar_valor_cientifico(mrs_ms_ratio, 6, forcar_notacao_cientifica=False)
            plt.text(0.65, 0.15, f'Mrs/Ms = {mrs_ms_formatado}', transform=plt.gca().transAxes, fontsize=24)
            
            if hcr_hc_ratio is not None:
                hcr_hc_formatado = formatar_valor_cientifico(hcr_hc_ratio, 6, forcar_notacao_cientifica=True)
                plt.text(0.65, 0.10, f'Hcr/Hc = {hcr_hc_formatado}', transform=plt.gca().transAxes, fontsize=24)
            else:
                plt.text(0.65, 0.10, f'Hcr/Hc = N/A', transform=plt.gca().transAxes, fontsize=24)
                
        
    except (ZeroDivisionError) as e:
        print(f"DEBUG - Error calculating ratios: {e}")
        interpretacao = "Not determined"
        mrs_ms_ratio = None
        hcr_hc_ratio = None
else:
    interpretacao = "Insufficient data"
    mrs_ms_ratio = None
    hcr_hc_ratio = None

plt.title('Magnetic Hysteresis Loop - RAR_03', fontsize=24, fontweight='bold')
plt.xlabel('Magnetic Field (T)', fontsize=24)
plt.ylabel('Magnetic Moment (Am²)', fontsize=24)
plt.legend(loc='upper right', fontsize=24)
plt.grid(True, alpha=0.3)

# Salvar como SVG (limpar caminho de saída)
caminho_svg = limpar_caminho(r'‪C:\Users\IMG\Desktop\IOLANDA_USPMAG_FINAL\DADOS FINAIS USPMAG_TODOS\Iolanda_VSM\TDAS MEDIDAS\RAR_03_HYS_Fig.svg')

try:
    plt.savefig(caminho_svg, format='svg', bbox_inches='tight', dpi=300)
    print(f"Figure saved as: {caminho_svg}")
except Exception as e:
    print(f"Error saving figure: {e}")
    # Tentar salvar em um caminho alternativo
    plt.savefig('RAR_03_HYS_Fig.svg', format='svg', bbox_inches='tight', dpi=300)
    print("Figure saved in current directory as RAR_03_HYS_Fig.svg")

plt.tight_layout()
plt.show()

# Relatório diagnóstico
print("\n" + "="*60)
print("DIAGNOSTIC REPORT - UNIT CORRECTION")
print("="*60)
print(f"Original detected unit in field: {unidade_detectada}")
print(f"Corrected field range: {campo_magnetico_tesla.min():.6f} to {campo_magnetico_tesla.max():.6f} T")

if hc_tesla is not None:
    hc_formatado_relatorio = formatar_valor_cientifico(hc_tesla, 6, forcar_notacao_cientifica=True)
    print(f"Corrected Hc: {hc_formatado_relatorio} T")
if hcr_tesla is not None:
    hcr_formatado_relatorio = formatar_valor_cientifico(hcr_tesla, 6, forcar_notacao_cientifica=True)
    print(f"Corrected Hcr: {hcr_formatado_relatorio} T")
    
if hc_tesla is not None and hcr_tesla is not None and hc_tesla != 0:
    razao_hcr_hc = hcr_tesla/hc_tesla
    razao_formatada = formatar_valor_cientifico(razao_hcr_hc, 6, forcar_notacao_cientifica=True)
    print(f"Hcr/Hc ratio: {razao_formatada}")

print("\n" + "="*60)
print("MINERALOGICAL ANALYSIS - MAGNETIC PARAMETERS")
print("="*60)

if 'mrs_ms_ratio' in locals() and mrs_ms_ratio is not None:
    mrs_ms_formatado_relatorio = formatar_valor_cientifico(mrs_ms_ratio, 6, forcar_notacao_cientifica=False)
    print(f"Mrs/Ms: {mrs_ms_formatado_relatorio}")
if 'hcr_hc_ratio' in locals() and hcr_hc_ratio is not None:
    hcr_hc_formatado_relatorio = formatar_valor_cientifico(hcr_hc_ratio, 6, forcar_notacao_cientifica=True)
    print(f"Hcr/Hc: {hcr_hc_formatado_relatorio}")

print("Processing completed with unit corrections and scientific formatting applied!")