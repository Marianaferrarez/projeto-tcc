"""
Pipeline principal: gera N "agentes" com personalidade Big Five induzida
(níveis sorteados aleatoriamente: Baixo/Médio/Alto em cada um dos 5 traços),
faz cada agente responder o BFI-10 (autorrelato de personalidade, usado
como checagem de manipulação) e o questionário IPA (perfil de investidor),
e salva tudo em um CSV para análise estatística posterior.

Uso:
    python gerar_agentes.py --n 20 --output resultados/piloto.csv
"""

import argparse
import csv
import difflib
import json
import os
import random
import re
import sys
import time

import requests

sys.stdout.reconfigure(encoding="utf-8")

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = os.environ.get("AGENTE_MODEL", "llama3.2:3b")
TEMPERATURE = 0.7
MAX_TENTATIVAS = 3

NIVEIS = ["Baixo", "Médio", "Alto"]
NIVEL_NUM = {"Baixo": 1, "Médio": 2, "Alto": 3}

# Mapeia o nome da dimensão no BFI-10 para o nome usado em perfis_personalidade.json
DIM_BFI_PARA_PERFIL = {
    "Extroversão": "Extroversão",
    "Afabilidade": "Afabilidade",
    "Consciência": "Consciência",
    "Neuroticismo": "Neuroticismo",
    "Abertura à Experiência": "Abertura à Experiência",
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE_DIR, "questionarios", "bfi44.json"), encoding="utf-8") as f:
    BFI44 = json.load(f)

with open(os.path.join(BASE_DIR, "questionarios", "ipa.json"), encoding="utf-8") as f:
    IPA = json.load(f)

with open(os.path.join(BASE_DIR, "perfis_personalidade.json"), encoding="utf-8") as f:
    PERFIS = json.load(f)["dimensoes"]

DIMENSOES = list(PERFIS.keys())

# Lookups para parsing de respostas textuais
ESCALA_BFI_TEXTO = {v.lower(): int(k) for k, v in BFI44["escala"].items()}

IPA_TEXTO_POR_QUESTAO = {
    q["id"]: {op["texto"].lower(): letra for letra, op in q["opcoes"].items()}
    for q in IPA["perguntas"]
}


# ---------------------------------------------------------------------------
# Sorteio e construção de prompts
# ---------------------------------------------------------------------------

def sortear_personalidade():
    return {dim: random.choice(NIVEIS) for dim in DIMENSOES}


def montar_system_prompt(personalidade):
    linhas = ["Você deve responder como uma pessoa com o seguinte perfil de personalidade:"]
    for dim, nivel in personalidade.items():
        linhas.append(f"- {dim} ({nivel}): {PERFIS[dim][nivel]}")
    linhas.append(
        "\nResponda TODAS as perguntas a seguir como essa pessoa responderia, "
        "de forma consistente com esse perfil. Não explique, não justifique, "
        "apenas dê as respostas no formato pedido."
    )
    return "\n".join(linhas)


def montar_prompt_bfi44():
    opcoes_str = " | ".join(f'"{v}"' for v in BFI44["escala"].values())
    linhas = [
        "Para cada afirmação abaixo, escreva o texto exato da opção escolhida logo após o símbolo →.",
        f"Opções: {opcoes_str}",
        "",
    ]
    for item in BFI44["itens"]:
        linhas.append(f"{item['id']}. Eu me vejo como alguém que {item['texto']} →")
    return "\n".join(linhas)


def montar_prompt_ipa():
    # Q1 (faixa etária) é atribuída aleatoriamente em gerar_agente() — ver nota abaixo.
    # O prompt apresenta apenas Q2-Q8 para o modelo responder.
    linhas = [
        "Para cada pergunta abaixo, escolha a opção que melhor representa você.",
        "Escreva o texto exato da opção escolhida, sem alterar nada.",
        "",
    ]
    for q in IPA["perguntas"]:
        if q["id"] == 1:
            continue  # faixa etária não se aplica a agentes de IA; atribuída aleatoriamente
        linhas.append(f"{q['id']}. {q['texto']}")
        for letra, op in q["opcoes"].items():
            linhas.append(f"   - {op['texto']}")
        linhas.append("")
    linhas.append(
        "Responda com exatamente 7 linhas (uma por pergunta, na ordem acima, perguntas 2 a 8). "
        "Em cada linha, escreva APENAS o texto exato da opção escolhida, "
        "sem letras, sem números, sem qualquer outro texto.\n"
        "Exemplo (primeiras 2 linhas):\n"
        "Entre 26% e 50%\n"
        "No máximo 5 anos"
    )
    linhas.append("\nResposta:")
    return "\n".join(linhas)


PROMPT_BFI44 = montar_prompt_bfi44()
PROMPT_IPA = montar_prompt_ipa()


# ---------------------------------------------------------------------------
# Chamada ao Ollama
# ---------------------------------------------------------------------------

def chamar_ollama(system_prompt, prompt):
    inicio = time.time()
    resp = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "system": system_prompt,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": TEMPERATURE, "num_predict": 512},
        },
        timeout=300,
    )
    resp.raise_for_status()
    dur = time.time() - inicio
    return resp.json()["response"].strip(), dur


# ---------------------------------------------------------------------------
# Parsing das respostas
# ---------------------------------------------------------------------------

def _limpar_linhas(texto):
    """Remove linhas vazias e prefixos numéricos como '1. ' ou '1) '."""
    linhas = []
    for linha in texto.strip().splitlines():
        linha = linha.strip()
        if not linha:
            continue
        linha = re.sub(r"^\d+[.)]\s*", "", linha)
        linha = re.sub(r"^[Pp]ergunta\s+\d+[.:)]\s*", "", linha)
        if linha:
            linhas.append(linha)
    return linhas


def _match_escala_bfi(resposta):
    """Mapeia texto de resposta para nota BFI (1-5). Retorna None se não encontrar."""
    resp = resposta.lower().strip()
    if resp in ESCALA_BFI_TEXTO:
        return ESCALA_BFI_TEXTO[resp]
    for texto, nota in ESCALA_BFI_TEXTO.items():
        if texto in resp or resp in texto:
            return nota
    # fuzzy match para typos do modelo (ex: "totalmete" → "totalmente")
    matches = difflib.get_close_matches(resp, ESCALA_BFI_TEXTO.keys(), n=1, cutoff=0.75)
    if matches:
        return ESCALA_BFI_TEXTO[matches[0]]
    return None


def _match_opcao_ipa(resposta, q_id):
    """Mapeia texto de resposta para letra de opção IPA. Retorna None se não encontrar."""
    resp = resposta.lower().strip()
    lookup = IPA_TEXTO_POR_QUESTAO[q_id]
    if resp in lookup:
        return lookup[resp]
    for texto, letra in lookup.items():
        if resp in texto or texto in resp:
            return letra
    # word overlap como último recurso
    resp_palavras = set(resp.split())
    melhor_letra, melhor_score = None, 0
    for texto, letra in lookup.items():
        score = len(resp_palavras & set(texto.split()))
        if score > melhor_score:
            melhor_score, melhor_letra = score, letra
    return melhor_letra


def parse_bfi44(texto):
    """Extrai 44 notas a partir do formato '1. resposta' gerado pelo modelo."""
    linhas = _limpar_linhas(texto)  # remove prefixos numéricos como "8. "
    notas = []
    for linha in linhas:
        nota = _match_escala_bfi(linha)
        if nota is not None:
            notas.append(nota)
    notas = notas[:44]
    if len(notas) != 44:
        return None
    return notas


def parse_ipa_sem_q1(texto):
    """Extrai 7 letras (a-d) para Q2-Q8 a partir de respostas em texto."""
    linhas = _limpar_linhas(texto)
    if len(linhas) < 7:
        return None
    q_ids = [q["id"] for q in IPA["perguntas"] if q["id"] != 1]
    letras = []
    for i, q_id in enumerate(q_ids):
        if i >= len(linhas):
            break
        letra = _match_opcao_ipa(linhas[i], q_id)
        if letra is not None:
            letras.append(letra)
    if len(letras) != 7:
        return None
    return letras


def parse_ipa(texto):
    """Extrai 8 letras (a-d). Mantido para compatibilidade com scripts de teste."""
    letras = re.findall(r"[a-dA-D]", texto)
    letras = [c.lower() for c in letras][:8]
    if len(letras) != 8:
        return None
    return letras


# ---------------------------------------------------------------------------
# Cálculo de escores
# ---------------------------------------------------------------------------

def calcular_bfi44(notas):
    """Recebe lista de 44 notas (na ordem dos itens do BFI44) e retorna
    a média por dimensão, já aplicando a reversão quando necessário."""
    soma = {dim: 0.0 for dim in DIMENSOES}
    conta = {dim: 0 for dim in DIMENSOES}
    for item, nota in zip(BFI44["itens"], notas):
        valor = (6 - nota) if item["reverso"] else nota
        soma[item["dimensao"]] += valor
        conta[item["dimensao"]] += 1
    return {dim: soma[dim] / conta[dim] for dim in DIMENSOES}


def calcular_ipa(letras):
    total = sum(q["opcoes"][letra]["pontos"] for q, letra in zip(IPA["perguntas"], letras))
    for faixa in IPA["pontuacao_perfil"]["classificacao"]:
        ini, fim = faixa["faixa_soma"].split(" a ")
        if int(ini) <= total <= int(fim):
            return total, faixa["perfil"]
    return total, None


# ---------------------------------------------------------------------------
# Geração de um agente
# ---------------------------------------------------------------------------

def gerar_agente(agente_id):
    personalidade = sortear_personalidade()
    system_prompt = montar_system_prompt(personalidade)

    resp_bfi44, notas, t_bfi44 = None, None, None
    for _ in range(MAX_TENTATIVAS):
        resp_bfi44, t_bfi44 = chamar_ollama(system_prompt, PROMPT_BFI44)
        notas = parse_bfi44(resp_bfi44)
        if notas is not None:
            break

    # Q1 (faixa etária) atribuída aleatoriamente — LLMs não têm idade real e
    # apresentam viés de resposta sistemático nessa pergunta (100% "a" observado
    # no dataset piloto de 299 agentes com llama3.2:3b).
    q1_aleatorio = random.choice(["a", "b", "c", "d"])

    resp_ipa, letras_q2q8, t_ipa = None, None, None
    for _ in range(MAX_TENTATIVAS):
        resp_ipa, t_ipa = chamar_ollama(system_prompt, PROMPT_IPA)
        letras_q2q8 = parse_ipa_sem_q1(resp_ipa)
        if letras_q2q8 is not None:
            break
    letras = [q1_aleatorio] + letras_q2q8 if letras_q2q8 is not None else None

    linha = {"agente_id": agente_id}

    for dim in DIMENSOES:
        linha[f"nivel_{dim}"] = personalidade[dim]
        linha[f"nivel_{dim}_num"] = NIVEL_NUM[personalidade[dim]]

    if notas is not None:
        bfi_scores = calcular_bfi44(notas)
        for dim in DIMENSOES:
            linha[f"bfi_{dim}"] = round(bfi_scores[dim], 2)
        linha["bfi_raw"] = ",".join(str(n) for n in notas)
    else:
        for dim in DIMENSOES:
            linha[f"bfi_{dim}"] = ""
        linha["bfi_raw"] = f"ERRO: {resp_bfi44!r}"

    linha["ipa_q1_atribuida"] = q1_aleatorio
    if letras is not None:
        score, perfil = calcular_ipa(letras)
        linha["ipa_respostas"] = ",".join(letras)
        linha["ipa_score"] = score
        linha["ipa_perfil"] = perfil
    else:
        linha["ipa_respostas"] = f"ERRO: {resp_ipa!r}"
        linha["ipa_score"] = ""
        linha["ipa_perfil"] = ""

    linha["tempo_bfi44_s"] = round(t_bfi44, 2) if t_bfi44 else ""
    linha["tempo_ipa_s"] = round(t_ipa, 2) if t_ipa else ""

    return linha


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, required=True, help="Número de agentes a gerar")
    parser.add_argument("--output", required=True, help="Caminho do CSV de saída")
    parser.add_argument("--seed", type=int, default=None, help="Seed para reprodutibilidade do sorteio")
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    campos = ["agente_id"]
    for dim in DIMENSOES:
        campos += [f"nivel_{dim}", f"nivel_{dim}_num"]
    for dim in DIMENSOES:
        campos.append(f"bfi_{dim}")
    campos += ["bfi_raw", "ipa_q1_atribuida", "ipa_respostas", "ipa_score", "ipa_perfil", "tempo_bfi44_s", "tempo_ipa_s"]

    novo_arquivo = not os.path.exists(args.output)

    agente_id_inicial = 0
    if not novo_arquivo:
        with open(args.output, encoding="utf-8") as f:
            agente_id_inicial = sum(1 for _ in f) - 1  # desconta o cabeçalho

    with open(args.output, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campos)
        if novo_arquivo:
            writer.writeheader()

        inicio_total = time.time()
        for i in range(args.n):
            t0 = time.time()
            linha = gerar_agente(agente_id_inicial + i)
            writer.writerow(linha)
            f.flush()
            dt = time.time() - t0
            print(
                f"[{i + 1}/{args.n}] agente_id={linha['agente_id']} "
                f"perfil_ipa={linha['ipa_perfil']!r} score={linha['ipa_score']!r} "
                f"({dt:.1f}s)"
            )

        total = time.time() - inicio_total
        print(f"\nConcluído: {args.n} agentes em {total:.1f}s ({total / args.n:.1f}s/agente em média)")
        print(f"Resultados salvos em: {args.output}")


if __name__ == "__main__":
    main()
