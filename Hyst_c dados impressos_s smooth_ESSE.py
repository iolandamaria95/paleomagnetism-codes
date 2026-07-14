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
            print(f"Codificação detectada: {codificacao}")
            return codificacao
        except UnicodeDecodeError:
            continue
    
    print("Não foi possível detectar a codificação. Usando 'latin-1' como padrão.")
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
        print(f"Erro ao processar valor_max_campo: {e}")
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
        print(f"Erro ao converter '{valor_string}' para float: {e}")
        return None

# Definir caminhos dos arquivos (aplicando limpeza)
arquivo_entrada = limpar_caminho(r'‪C:\Users\IMG\Desktop\IOLANDA_USPMAG_FINAL\DADOS FINAIS USPMAG_TODOS\Iolanda_VSM\TDAS MEDIDAS\RAR_02_HYS')
arquivo_saida = limpar_caminho(r'‪C:\Users\IMG\Desktop\IOLANDA_USPMAG_FINAL\DADOS FINAIS USPMAG_TODOS\Iolanda_VSM\TDAS MEDIDAS\RAR_02_HYS_Plot')

# Extrair dados entre as linhas especificadas
print("Extraindo dados entre linhas...")
extrair_dados_entre_linhas(arquivo_entrada, arquivo_saida, 87, 2089)

# Arquivo com valores de Saturação, Remanência e Coercividade
arquivo_valores = limpar_caminho(r'‪C:\Users\IMG\Desktop\IOLANDA_USPMAG_FINAL\DADOS FINAIS USPMAG_TODOS\Iolanda_VSM\TDAS MEDIDAS\RAR_02_HYS')

# Extrair valores dos parâmetros magnéticos
print("Extraindo parâmetros magnéticos...")
Ms = extrair_valor_palavra_chave(arquivo_valores, "Saturation")
Mrs = extrair_valor_palavra_chave(arquivo_valores, "Remanence")
Hc = extrair_valor_palavra_chave(arquivo_valores, "Coercivity")

# Arquivo contendo o valor de Coercividade Remanente
arquivo_coercivity_remanent = limpar_caminho(r'‪C:\Users\IMG\Desktop\IOLANDA_USPMAG_FINAL\DADOS FINAIS USPMAG_TODOS\Iolanda_VSM\TDAS MEDIDAS\RAR_02_BF')
Hcr = extrair_valor_palavra_chave(arquivo_coercivity_remanent, "Coercivity (remanent)")

print(f"Parâmetros extraídos:")
print(f"Ms (Saturação): {Ms}")
print(f"Mrs (Remanência): {Mrs}")
print(f"Hc (Coercividade): {Hc}")
print(f"Hcr (Coercividade Remanente): {Hcr}")

# Carregar dados do arquivo CSV
arquivo_csv = limpar_caminho(r'‪C:\Users\IMG\Desktop\IOLANDA_USPMAG_FINAL\DADOS FINAIS USPMAG_TODOS\Iolanda_VSM\TDAS MEDIDAS\RAR_02_HYS_Plot')

try:
    df = pd.read_csv(arquivo_csv, header=None)
    print(f"Arquivo CSV carregado com sucesso. Dimensões: {df.shape}")
except Exception as e:
    print(f"Erro ao carregar CSV: {e}")
    # Tentar com diferentes codificações
    for encoding in ['utf-8', 'latin-1', 'windows-1252']:
        try:
            df = pd.read_csv(arquivo_csv, header=None, encoding=encoding)
            print(f"CSV carregado com codificação {encoding}")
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
except Exception as e:
    print(f"Erro ao converter dados para numérico: {e}")

valor_max_campo = campo_magnetico.abs().max()
print(f"Valor máximo do campo BRUTO: {valor_max_campo}")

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
    print(f"CORREÇÃO: Convertendo de A/m para Tesla (μ₀ = {mu_0:.2e})")
else:  # Já em Tesla
    unidade_detectada = 'T'
    campo_magnetico_tesla = campo_magnetico
    campo_corrigido_tesla = campo_corrigido
    print(f"CORREÇÃO: Dados já em Tesla")

print(f"Unidade detectada: {unidade_detectada}")
print(f"Range do campo corrigido: {campo_magnetico_tesla.min():.4f} a {campo_magnetico_tesla.max():.4f} T")

# CORREÇÃO: Usar função auxiliar para converter strings para float
hc_valor = converter_string_para_float(Hc)
hcr_valor = converter_string_para_float(Hcr)

print(f"\nDEBUG - Valores convertidos:")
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
        print(f"DEBUG - Hc convertido de A/m para Tesla: {hc_tesla:.6E} T")
    else:
        hc_tesla = hc_valor
        print(f"DEBUG - Hc já em Tesla: {hc_tesla}")

if hcr_valor is not None:
    # Verificar se Hcr está com valor muito baixo (possível erro na extração)
    print(f"DEBUG - Valor bruto Hcr: {hcr_valor}")
    if abs(hcr_valor) < 1e-3:  # Valor muito baixo, possível erro
        print("AVISO: Valor de Hcr muito baixo, pode haver erro na extração do arquivo")
        hcr_tesla = None  # Marcar como inválido
    else:
        if unidade_detectada == 'A/m':
            hcr_tesla = hcr_valor * mu_0  # A/m para Tesla
            print(f"DEBUG - Hcr convertido de A/m para Tesla: {hcr_tesla:.6E} T")
        else:
            hcr_tesla = hcr_valor
            print(f"DEBUG - Hcr já em Tesla: {hcr_tesla}")
else:
    hcr_tesla = None

print(f"DEBUG - Valores finais:")
print(f"hc_tesla: {hc_tesla}")
print(f"hcr_tesla: {hcr_tesla}")

# Criar a figura
plt.figure(figsize=(12, 8))

# Curva sem correção
if magnetizacao_sem_correcao is not None:
    plt.plot(campo_magnetico_tesla, magnetizacao_sem_correcao, 
             label='Sem Correção', linestyle='-', color='red', linewidth=0.8)

# Curva corrigida
if campo_corrigido_tesla is not None and magnetizacao_corrigida is not None:
    plt.plot(campo_corrigido_tesla, magnetizacao_corrigida, 
             label='Corrigida', linestyle='-', color='blue', linewidth=0.8)

# Configurar a formatação dos valores no eixo y em notação científica
plt.ticklabel_format(style='sci', axis='y', scilimits=(0,0))

# Remover ticks dos eixos superior e direito
plt.tick_params(axis='x', top=False)
plt.tick_params(axis='y', right=False)

# Adicionar linhas centrais nos eixos
plt.axhline(0, color='black', linestyle='-', linewidth=0.5)  
plt.axvline(0, color='black', linestyle='-', linewidth=0.5)  

# Adicionar os valores extraídos no gráfico
texto_y = 0.85  # Posição inicial no eixo y
if Ms is not None:
    plt.text(0.02, texto_y, f'Ms = {Ms} Am²', transform=plt.gca().transAxes)
    texto_y -= 0.05

if Mrs is not None:
    plt.text(0.02, texto_y, f'Mrs = {Mrs} Am²', transform=plt.gca().transAxes)
    texto_y -= 0.05

if hc_tesla is not None:
    plt.text(0.02, texto_y, f'Hc = {hc_tesla:.6E} T', transform=plt.gca().transAxes)
    texto_y -= 0.05

if hcr_tesla is not None:
    plt.text(0.02, texto_y, f'Hcr = {hcr_tesla:.6E} T', transform=plt.gca().transAxes)

# Calcular razões importantes para classificação mineralógica (manter no gráfico, remover interpretação)
if Ms and Mrs and hc_tesla is not None:
    try:
        ms_val = converter_string_para_float(Ms)
        mrs_val = converter_string_para_float(Mrs)
        
        if ms_val is not None and mrs_val is not None:
            print(f"DEBUG - Valores para cálculo:")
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
                print("AVISO: Razão Hcr/Hc não pode ser calculada (Hcr inválido ou não disponível)")
            
            print(f"DEBUG - Razões calculadas:")
            print(f"Mrs/Ms: {mrs_ms_ratio}")
            print(f"Hcr/Hc: {hcr_hc_ratio if hcr_hc_ratio is not None else 'N/A'}")
            
            # MANTER: Razões no gráfico
            plt.text(0.65, 0.15, f'Mrs/Ms = {mrs_ms_ratio:.3f}', transform=plt.gca().transAxes)
            if hcr_hc_ratio is not None:
                plt.text(0.65, 0.10, f'Hcr/Hc = {hcr_hc_ratio:.3f}', transform=plt.gca().transAxes)
            else:
                plt.text(0.65, 0.10, f'Hcr/Hc = N/A', transform=plt.gca().transAxes)
            
            
                
          
        
    except (ZeroDivisionError) as e:
        print(f"DEBUG - Erro ao calcular razões: {e}")
        interpretacao = "Não determinada"
        mrs_ms_ratio = None
        hcr_hc_ratio = None
else:
    interpretacao = "Dados insuficientes"
    mrs_ms_ratio = None
    hcr_hc_ratio = None

plt.title('Curva de Histerese Magnética - RAR_02', fontsize=14, fontweight='bold')
plt.xlabel('Campo Magnético (T)', fontsize=12)
plt.ylabel('Momento Magnético (Am²)', fontsize=12)
plt.legend(loc='upper right')
plt.grid(True, alpha=0.3)

# Salvar como SVG (limpar caminho de saída)
caminho_svg = limpar_caminho(r'‪C:\Users\IMG\Desktop\IOLANDA_USPMAG_FINAL\DADOS FINAIS USPMAG_TODOS\Iolanda_VSM\TDAS MEDIDAS\RAR_02_HYS_Fig.svg')

try:
    plt.savefig(caminho_svg, format='svg', bbox_inches='tight', dpi=300)
    print(f"Figura salva como: {caminho_svg}")
except Exception as e:
    print(f"Erro ao salvar figura: {e}")
    # Tentar salvar em um caminho alternativo
    plt.savefig('RAR_02_HYS_Fig.svg', format='svg', bbox_inches='tight', dpi=300)
    print("Figura salva no diretório atual como RAR_02_HYS_Fig.svg")

plt.tight_layout()
plt.show()

# Relatório diagnóstico
print("\n" + "="*60)
print("RELATÓRIO DIAGNÓSTICO - CORREÇÃO DE UNIDADES")
print("="*60)
print(f"Unidade original detectada no campo: {unidade_detectada}")
print(f"Range do campo corrigido: {campo_magnetico_tesla.min():.6f} a {campo_magnetico_tesla.max():.6f} T")

if hc_tesla is not None:
    print(f"Hc corrigido: {hc_tesla:.6E} T")
if hcr_tesla is not None:
    print(f"Hcr corrigido: {hcr_tesla:.6E} T")
    
if hc_tesla is not None and hcr_tesla is not None and hc_tesla != 0:
    print(f"Razão Hcr/Hc: {hcr_tesla/hc_tesla:.3f}")

print("\n" + "="*60)
print("ANÁLISE MINERALÓGICA - PARÂMETROS MAGNÉTICOS")
print("="*60)

if 'mrs_ms_ratio' in locals() and mrs_ms_ratio is not None:
    print(f"Mrs/Ms: {mrs_ms_ratio:.3f}")
if 'hcr_hc_ratio' in locals() and hcr_hc_ratio is not None:
    print(f"Hcr/Hc: {hcr_hc_ratio:.3f}")


print("Processamento concluído com correções de unidade aplicadas!")