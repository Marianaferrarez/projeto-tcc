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

with open(os.path.join(BASE_DIR, "questionarios", "bfi10.json"), encoding="utf-8") as f:
    BFI10 = json.load(f)

with open(os.path.join(BASE_DIR, "questionarios", "ipa.json"), encoding="utf-8") as f:
    IPA = json.load(f)

with open(os.path.join(BASE_DIR, "perfis_personalidade.json"), encoding="utf-8") as f:
    PERFIS = json.load(f)["dimensoes"]

DIMENSOES = list(PERFIS.keys())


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


def montar_prompt_bfi10():
    linhas = [
        BFI10["instrucoes"],
        "",
        "Escala: " + " | ".join(f"{k} = {v}" for k, v in BFI10["escala"].items()),
        "",
        "Afirmações:",
    ]
    for item in BFI10["itens"]:
        linhas.append(f"{item['id']}. {item['texto']}")
    linhas.append(
        "\nDê uma nota de 1 a 5 para cada afirmação, na ordem acima. "
        "Responda APENAS com os 10 números separados por vírgula, "
        "sem mais nenhum texto. Exemplo de formato: 3,4,2,5,1,4,3,2,5,4"
    )
    linhas.append("\nResposta:")
    return "\n".join(linhas)


def montar_prompt_ipa():
    # Q1 (faixa etária) é atribuída aleatoriamente em gerar_agente() — ver nota abaixo.
    # O prompt apresenta apenas Q2-Q8 para o modelo responder.
    linhas = ["Para cada pergunta abaixo, escolha a alternativa (a, b, c ou d) que melhor representa você.", ""]
    for q in IPA["perguntas"]:
        if q["id"] == 1:
            continue  # faixa etária não se aplica a agentes de IA; atribuída aleatoriamente
        linhas.append(f"{q['id']}. {q['texto']}")
        for letra, op in q["opcoes"].items():
            linhas.append(f"   {letra}) {op['texto']}")
        linhas.append("")
    linhas.append(
        "Dê uma resposta (a, b, c ou d) para cada pergunta, na ordem acima (perguntas 2 a 8). "
        "Responda APENAS com as 7 letras separadas por vírgula, "
        "sem mais nenhum texto. Exemplo de formato: c,b,d,a,c,b,d"
    )
    linhas.append("\nResposta:")
    return "\n".join(linhas)


def parse_ipa_sem_q1(texto):
    """Extrai 7 letras (a-d) correspondentes às Q2-Q8. Retorna None se não conseguir."""
    letras = re.findall(r"[a-dA-D]", texto)
    letras = [c.lower() for c in letras][:7]
    if len(letras) != 7:
        return None
    return letras


PROMPT_BFI10 = montar_prompt_bfi10()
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
            "options": {"temperature": TEMPERATURE},
        },
        timeout=300,
    )
    resp.raise_for_status()
    dur = time.time() - inicio
    return resp.json()["response"].strip(), dur


# ---------------------------------------------------------------------------
# Parsing das respostas
# ---------------------------------------------------------------------------

def parse_bfi10(texto):
    """Extrai 10 notas (1-5). Retorna None se não conseguir extrair 10 valores."""
    numeros = re.findall(r"\d+", texto)
    numeros = [int(n) for n in numeros][:10]
    if len(numeros) != 10:
        return None
    # garante que cada nota fique no intervalo válido 1-5
    numeros = [min(5, max(1, n)) for n in numeros]
    return numeros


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

def calcular_bfi10(notas):
    """Recebe lista de 10 notas (na ordem dos itens do BFI10) e retorna
    a média por dimensão, já aplicando a reversão quando necessário."""
    soma = {dim: 0.0 for dim in DIMENSOES}
    conta = {dim: 0 for dim in DIMENSOES}
    for item, nota in zip(BFI10["itens"], notas):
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

    resp_bfi10, notas, t_bfi10 = None, None, None
    for _ in range(MAX_TENTATIVAS):
        resp_bfi10, t_bfi10 = chamar_ollama(system_prompt, PROMPT_BFI10)
        notas = parse_bfi10(resp_bfi10)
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
        bfi_scores = calcular_bfi10(notas)
        for dim in DIMENSOES:
            linha[f"bfi_{dim}"] = round(bfi_scores[dim], 2)
        linha["bfi_raw"] = ",".join(str(n) for n in notas)
    else:
        for dim in DIMENSOES:
            linha[f"bfi_{dim}"] = ""
        linha["bfi_raw"] = f"ERRO: {resp_bfi10!r}"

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

    linha["tempo_bfi10_s"] = round(t_bfi10, 2) if t_bfi10 else ""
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
    campos += ["bfi_raw", "ipa_q1_atribuida", "ipa_respostas", "ipa_score", "ipa_perfil", "tempo_bfi10_s", "tempo_ipa_s"]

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
